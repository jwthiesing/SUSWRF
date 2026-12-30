import unittest, threading, http.client, struct, json, zlib
from types import SimpleNamespace as N
from unittest.mock import patch
from arhtmodelviewer import volume,server,backend
from tests.chase_benchmark import grids

@unittest.skipIf(backend.plain_paths(),'requires CUDA')
class WeatherLock(unittest.TestCase):
    def test_live_state_detached_before_extraction(self):
        import cupy as cp,numpy as np
        fields,patches=grids(cp,np,volume,True)
        lock=threading.Lock()
        engine=N(t=13.,patches=patches[:1],nest_patches=lambda:patches[1:])
        run=N(lock=lock,engine=engine,env=None,vol_fields=(fields,13.),run_dir='lock',ra_on=lambda:False)
        srv=server._Server(('127.0.0.1',0),server.Handler)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        self.addCleanup(srv.shutdown)
        extract=volume.extract
        before=extract(fields,[-50000,-50000,50000,50000],'cloud',{p.id:p for p in patches},wind=True,t=13.)
        checks=[]
        def encode(*a,**kw):
            self.assertTrue(lock.acquire(False))
            try:
                engine.t=14.
                for p in patches:
                    getattr(p.state,volume.CLOUD_SPECIES[0]).fill(0)
                    p.state.u.fill(99)
                checks.append(True)
            finally:
                lock.release()
            return extract(*a,**kw)
        with patch.object(server.APP,'sim',run),patch.object(volume,'extract',side_effect=encode):
            c=http.client.HTTPConnection('127.0.0.1',srv.server_port,timeout=60)
            self.addCleanup(c.close)
            c.request('GET','/api/volume?field=cloud&wind=1&x0=-50&x1=50&y0=-50&y1=50')
            r=c.getresponse()
            self.assertEqual(r.status,200)
            self.assertIn('lock;dur=',r.getheader('Server-Timing'))
            data=zlib.decompress(r.read())
            self.assertEqual(checks,[True])
            self.assertEqual(len(data),len(before))
            self.assertTrue(data==before,'mixed model steps in weather payload')
            self.assertEqual(json.loads(data[4:4+struct.unpack('<I',data[:4])[0]])['t'],13)
