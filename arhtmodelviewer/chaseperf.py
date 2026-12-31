"""Player state lives outside the simulation interpreter. Only inherited pipes, no new port."""
import multiprocessing as mp
import threading
import queue
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict


def _players(pipes):
    from . import chase
    methods = {k: getattr(chase, k) for k in (
        'host','allowed','join','sync','chat','role','leave','get_decal','set_decal','positions')}
    methods['enabled'] = lambda: chase._HOST['on']
    def listen(pipe):
        try:
            while True:
                op, args = pipe.recv()
                try:
                    result = methods[op](*args)
                    response = ('ok', result)
                except Exception as exc:
                    response = ('denied' if isinstance(exc, PermissionError) else 'invalid', str(exc))
                pipe.send(response)
        except (EOFError, OSError):
            pass
    threads = [threading.Thread(target=listen, args=(p,), daemon=True) for p in pipes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

class Players:
    def __init__(self):
        self.proc = None
        self.channels = {}
    def start(self):
        ctx = mp.get_context('spawn')
        children = []
        for lane, count in [('sync', 3), ('control', 3), ('join', 2)]:
            q = self.channels[lane] = queue.Queue()
            for _ in range(count):
                here, there = ctx.Pipe()
                children.append(there)
                q.put(here)
        self.proc = ctx.Process(target=_players, args=(children,), daemon=True, name='ChaseSync')
        self.proc.start()
        for p in children:
            p.close()
        self.call('enabled')
    def call(self, op, *args):
        if self.proc is None:
            from . import chase
            return chase._HOST['on'] if op == 'enabled' else getattr(chase, op)(*args)
        lane = op if op in ('sync','join') else 'control'
        if op == 'allowed' and args[0] == '/api/c/sync':
            lane = 'sync'
        q = self.channels[lane]
        try:
            p = q.get(timeout=2)
        except queue.Empty:
            raise PermissionError('Chase server busy, retry shortly')
        try:
            p.send((op,args))
            if not p.poll(10):
                p.close()
                raise EOFError()
            status, result = p.recv()
        except (EOFError, OSError):
            raise PermissionError('Chase worker unavailable. Restart the viewer.')
        finally:
            if not p.closed:
                q.put(p)
        if status == 'denied':
            raise PermissionError(result)
        if status != 'ok':
            raise ValueError(result)
        return result
    def close(self):
        if self.proc:
            for q in self.channels.values():
                while not q.empty():
                    q.get_nowait().close()
            self.proc.join(2)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(2)
            self.proc = None

players = Players()
# Limit live weather jobs. Concurrent identical boxes share one compressed result.
class Weather:
    def __init__(self):
        self.work = ThreadPoolExecutor(1, thread_name_prefix='weather')
        self.lock = threading.Lock()
        self.jobs = OrderedDict()
        self.next_send = 0.
        self.clients = {}
        self.budget = 8 * 1024**2
    def get(self, key, build):
        with self.lock:
            now = time.monotonic()
            for k, (at,f) in list(self.jobs.items()):
                if f.done() and (now-at > 0.85 or f.exception() or len(self.jobs)>5):
                    del self.jobs[k]
            if key not in self.jobs:
                # Bound device memory to one snapshot. Supersede a queued
                # request for the same run/box at an older step.
                for k, (_, pending) in list(self.jobs.items()):
                    if k[:3] == key[:3] and k[4:] == key[4:] and k[3] < key[3] and pending.cancel():
                        del self.jobs[k]
                if len(self.jobs) >= 8:
                    return None
                self.jobs[key] = now, self.work.submit(build)
            job = self.jobs[key][1]
        from concurrent.futures import CancelledError
        try:
            return job.result()
        except CancelledError:
            return None
    def slow(self, who, tier):
        now = time.monotonic()
        with self.lock:
            state = self.clients.setdefault(who,[0,0,0])
            if state[1] <= now or tier >= state[0]:
                state[:2] = tier,now+6

    def write(self, stream, data, tier, who):
        if tier:
            self.slow(who,tier)
        with self.lock:
            now = time.monotonic()
            for name,state in list(self.clients.items()):
                if max(state[1:]) < now-60:
                    del self.clients[name]
        for i in range(0,len(data),16384):
            part = memoryview(data)[i:i+16384]
            # Reserve the player's slot before the aggregate slot. Slow peers
            # cannot hold the uplink queue while waiting for their own budget.
            with self.lock:
                now = time.monotonic()
                state = self.clients.setdefault(who,[0,0,0])
                mode = state[0] if state[1] > now else 0
                at = max(now,state[2])
                state[2] = at + len(part)/((8,2,.75)[mode]*1024**2)
            if at > now:
                time.sleep(at-now)
            with self.lock:
                now = time.monotonic()
                at = max(self.next_send,now)
                self.next_send = at + len(part)/self.budget
            if at > now:
                time.sleep(at-now)
            stream.write(part)
            with stats.lock:
                stats.sent += len(part)

weather = Weather()

def quality(tier):
    # Main width, vertical levels, inset width, number of detailed insets.
    w,h,s,n = [(200,72,160,4),(136,56,112,2),(96,40,80,1)][tier]
    return dict(max_side=w,nz=h,inset_side=s,inset_count=n)

class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.sample = time.monotonic(), time.process_time()
        self.sent = self.sync = self.cpu = self.mbps = 0
        self.vram = 'n/a'
        self.refresh = 0.

    def gpu(self):
        import subprocess
        if sys.platform == 'darwin':        # what the whole Mac's GPU has in use (the browser's too), of the memory it shares with the processor
            try:
                text = subprocess.check_output(['/usr/sbin/ioreg','-r','-d','1','-c','IOAccelerator'],timeout=3,stderr=subprocess.DEVNULL)
                used = max(map(int,re.findall(rb'"In use system memory"=(\d+)',text)))
                total = os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
                self.vram = f'{used/2**30:.1f}/{total/2**30:.0f} GiB'
            except Exception:
                self.vram = 'n/a'
            return
        try:
            data = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total',
                '--format=csv,noheader,nounits'],timeout=3,stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            used,total = map(int,data.splitlines()[0].split(b','))
            self.vram = f'{used/1024:.1f}/{total/1024:.1f} GiB'
        except Exception:
            self.vram = 'n/a'

    def read(self):
        with self.lock:
            now, cpu = time.monotonic(), time.process_time()
            elapsed = now-self.sample[0]
            if elapsed >= 1:
                self.cpu = round(100*(cpu-self.sample[1])/elapsed/(os.cpu_count() or 1),1)
                self.mbps = round(self.sent*8/elapsed/1e6,2)
                self.sent = 0
                self.sample = now,cpu
            if now >= self.refresh:
                self.refresh = now+5
                threading.Thread(target=self.gpu, daemon=True).start()
            return dict(cpu=self.cpu,mbps=self.mbps,vram=self.vram,sync=round(self.sync,1))

stats = Stats()

