"""Sharing the feeds with other computers from the page (Radar tab), without starting the app with --lan.

The app answers this computer only (127.0.0.1).  While sharing is on it also listens on each of this computer's network addresses, one listener
an address, so GR2Analyst on another PC, or in a virtual machine such as Parallels, can poll it.  What they get is what --lan gives: the
polling feed, the phone remote behind its PIN and chase mode's page while hosting is on (server.Handler._remote_refused).  Addresses come and
go (a virtual machine that starts, another Wi-Fi), so they are looked at again every EVERY seconds.  The switch is kept in
output/cache/share.json."""
from __future__ import annotations

import json
import logging
import threading

from . import PROJECT

log = logging.getLogger(__name__)
CONFIG = PROJECT / "output" / "cache" / "share.json"
EVERY = 5.0


class Sharing:
    def __init__(self, addresses, listen, changed):
        """``addresses()`` -> this computer's; ``listen(address)`` -> a server for it (raises OSError); ``changed(addresses shared)``."""
        self._addresses, self._listen, self._changed = addresses, listen, changed
        self._lock, self._wake = threading.RLock(), threading.Event()
        self._open, self._thread = {}, None
        self.on, self.forced, self.error = False, False, ""

    def start(self, forced: bool = False) -> None:
        """At the app's start.  ``forced``: started with --lan, so the app itself listens everywhere already."""
        self.forced = forced
        if not forced and self._kept():
            self.switch(True, keep=False)

    @staticmethod
    def _kept() -> bool:
        try:
            return json.loads(CONFIG.read_text(encoding="utf-8")).get("on") is True
        except (OSError, ValueError, AttributeError):
            return False

    def switch(self, on: bool, keep: bool = True) -> None:
        if self.forced:
            return
        with self._lock:
            self.on, self.error = bool(on), ""
            if keep:
                try:
                    CONFIG.parent.mkdir(parents=True, exist_ok=True)
                    CONFIG.write_text(json.dumps({"on": self.on}), encoding="utf-8")
                except OSError as e:
                    log.warning("the sharing switch was not saved: %s", e)
            self._look()
            if self.on and self._thread is None:
                self._thread = threading.Thread(target=self._watch, name="sharing", daemon=True)
                self._thread.start()

    def _watch(self) -> None:
        while not self._wake.wait(EVERY):
            with self._lock:
                if not self.on:
                    self._thread = None
                    return
                try:
                    self._look()
                except Exception:
                    log.exception("sharing")

    def _look(self) -> None:
        """Listen on the addresses there are now, and no others."""
        want = list(self._addresses()) if self.on else []
        before = list(self._open)
        for a in [a for a in self._open if a not in want]:
            s = self._open.pop(a)
            threading.Thread(target=lambda s=s: (s.shutdown(), s.server_close()), daemon=True).start()
        for a in want:
            if a in self._open:
                continue
            try:
                s = self._listen(a)
            except OSError as e:
                self.error = f"{a}: {e.strerror or e}"
                continue
            threading.Thread(target=s.serve_forever, name=f"share-{a}", daemon=True).start()
            self._open[a] = s
        if self._open:
            self.error = ""
        if list(self._open) != before or not self.on:
            self._changed([a for a in want if a in self._open])

    def state(self) -> dict:
        return {"on": self.on or self.forced, "forced": self.forced, "error": self.error}
