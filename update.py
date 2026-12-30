"""Atmos-WRF on Linux, WSL2 and Macs: updates this folder to the newest GitHub release when the app starts (called by
Atmos-WRF-AMD.sh and Atmos-WRF-Mac.command).  The same rules, .update folder and exit codes as update.ps1, which does it on Windows.

    python3 update.py [--project FOLDER] [--url URL] [--port 8830]

Only what a release ships is replaced: saved runs, setups, config, imported soundings, ERA5 files and the runtime
stay.  The replaced version is kept in .update/previous until the next update.  Offline, or on any error, the version
that is here starts as usual.
Not used in a git checkout, with ARHTMODELVIEWER_NO_UPDATE=1, or while the app is running.

Exit code: 0 start the app; 10 the files changed, start the launcher again; 20 the folder is half updated.
Runs on the system's Python, before the app's own packages are there: the standard library only.
"""
import argparse
import fcntl
import os
import re
import shutil
import socket
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/HoneycuttWX/SUSWRF"
KEEP = {"output", "runtime", "setups", "config", ".update", ".git"}
MAC = "Atmos-WRF-Mac.command"
ON_MAC = sys.platform == "darwin"
NEEDED = ("arhtmodelviewer/__init__.py",) if ON_MAC else ("Atmos-WRF-AMD.sh", "arhtmodelviewer/__init__.py")
VERSION = r"\d+(?:\.\d+){1,3}"


def folder_version(folder):
    """The version of an unpacked folder: CHANGELOG.md's first heading."""
    with open(folder / "CHANGELOG.md", encoding="utf-8") as f:
        m = re.match(rf"# ({VERSION})\b", f.readline())
    if not m:
        raise ValueError(f"no version at the top of {folder}/CHANGELOG.md")
    return m[1]


def number(version):
    """3.6 and 3.6.0 are the same version."""
    n = [int(x) for x in version.split(".")]
    return n + [0] * (4 - len(n))


# ---------------------------------------------------------- the only calls that change the app's files: each all or nothing
def move(a, b):
    os.replace(a, b)


def link(a, b):
    os.link(a, b)


def unlink(a):
    os.unlink(a)


def there(p):
    return os.path.lexists(p)


def is_dir(p):
    return p.is_dir() and not p.is_symlink()


def remove_tree(p):
    if is_dir(p):
        shutil.rmtree(p)
    elif there(p):
        p.unlink()


class Swap:
    def __init__(self, project):
        self.project, self.work = project, project / ".update"
        self.new, self.previous = self.work / "new", self.work / "previous"
        self.journal = self.work / "journal.txt"            # there only while files are being swapped
        self.no_mac = self.work / "no-mac.txt"              # the tag of the last release seen without the Mac launcher

    def shipped(self):
        """What the release replaces: each top-level item, but in data and era5-input only the items it ships."""
        dirs, files = [], []
        for i in sorted(self.new.iterdir()):
            if i.name in KEEP:
                continue
            if i.name in ("data", "era5-input") and is_dir(i):
                dirs += [f"{i.name}/{c.name}" for c in sorted(i.iterdir()) if (i.name, c.name) != ("data", "imported")]
            else:
                (dirs if is_dir(i) else files).append(i.name)
        return dirs + files                                 # the launchers last

    def swap_in(self, item):
        live, new, old = self.project / item, self.new / item, self.previous / item
        old.parent.mkdir(parents=True, exist_ok=True)
        live.parent.mkdir(parents=True, exist_ok=True)
        if there(live):
            if is_dir(live):
                move(live, old)
            else:                                           # an interruption never leaves the folder without its launcher
                link(live, old)
        move(new, live)

    def undo(self):
        """Puts the journal's items back.  Safe to repeat: each item's place says what is left to do."""
        for item in reversed(self.journal.read_text(encoding="utf-8").splitlines()):
            live, new, old = self.project / item, self.new / item, self.previous / item
            if there(old) and not is_dir(old):
                if not there(new):                          # so that a repeat does not take this file for an added one
                    link(live, new)
                if there(live) and os.path.samestat(os.lstat(old), os.lstat(live)):
                    unlink(old)                             # not swapped yet (a Mac may refuse a rename onto itself)
                else:
                    move(old, live)
            elif there(old):
                if there(live):
                    move(live, new)
                move(old, live)
            elif there(live) and not there(new):
                move(live, new)                             # the release added it
        unlink(self.journal)

    def undo_or_stop(self):
        try:
            self.undo()
        except (OSError, ValueError) as e:                  # (ValueError: a damaged journal)
            print(f"The last update could not be undone: {e}")
            print("Close every program that uses this folder (or restart the PC), then start the app again.")
            print("If this comes back, unpack a fresh copy of the release in a new folder.")
            sys.exit(20)


# ---------------------------------------------------------- GitHub
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def request(url):
    return urllib.request.Request(url, headers={"User-Agent": "Atmos-WRF"})


def latest_release(url):
    """(tag, version) of the newest release, or None: releases/latest redirects to its tag (no request limit)."""
    to = ""
    try:
        urllib.request.build_opener(NoRedirect).open(request(f"{url}/releases/latest"), timeout=4).close()
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308):
            raise
        to = e.headers.get("Location") or ""
    m = re.search(rf"/releases/tag/(v?({VERSION}))$", to)
    return (m[1], m[2]) if m else None


def download(url, path):
    with urllib.request.urlopen(request(url), timeout=20) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)
        size = r.headers.get("Content-Length")
        if size is not None and f.tell() != int(size):
            raise OSError("the download was cut off")


def running(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def take_lock(work):
    lock = open(work / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another window is updating this folder: start the app again when it is done.")
        sys.exit(20)
    return lock


def update(project, url, port):
    s = Swap(project)
    lock = None
    if there(project / ".git"):
        return 0
    try:
        if s.work.is_dir():
            lock = take_lock(s.work)
            if s.journal.exists():
                print("The last update was interrupted: putting the previous version back...")
                s.undo_or_stop()
                return 10
        if os.environ.get("ARHTMODELVIEWER_NO_UPDATE") == "1" or running(port):
            return 0
        here, latest = folder_version(project), latest_release(url)
        if not latest or number(latest[1]) <= number(here):
            return 0
        tag, version = latest
        if ON_MAC and s.no_mac.is_file() and s.no_mac.read_bytes() == tag.encode():
            print(f"SUS-WRF {version} is out, but not for Macs yet: staying on {here}.")
            return 0
        print(f"Updating SUS-WRF {here} to {version} (about 60 MB)...", flush=True)
        s.work.mkdir(exist_ok=True)
        lock = lock or take_lock(s.work)
        archive, x = s.work / "release.zip", s.work / "x"
        remove_tree(x)
        remove_tree(s.new)
        download(f"{url}/archive/refs/tags/{tag}.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(x)
        archive.unlink()
        os.replace(next(x.iterdir()), s.new)
        remove_tree(x)
        for f in NEEDED:
            if not (s.new / f).is_file():
                raise ValueError(f"the release has no {f}")
        if (s.new / MAC).is_file():
            (s.new / MAC).chmod(0o755)                      # zipfile drops it, and Finder would not start the file
        got = folder_version(s.new)
        if number(got) != number(version):
            raise ValueError(f"release {tag} holds version {got}")
        # Without the Mac launcher it would leave a Mac with an app that does not run there.  Only here, where the rest of
        # the release is known to be good, is its tag kept: it is not downloaded again, a later release is.
        if ON_MAC and not (s.new / MAC).is_file():
            remove_tree(s.new)
            s.no_mac.write_bytes(tag.encode())
            raise ValueError(f"the release has no {MAC}")

        remove_tree(s.previous)
        items = s.shipped()
        part = s.work / "journal.part"
        part.write_text("\n".join(items) + "\n", encoding="utf-8")
        os.sync()                                           # a power cut must not leave an empty journal
        os.replace(part, s.journal)
        for item in items:
            s.swap_in(item)
        unlink(s.journal)                                   # from here on the update is done
        print(f"Updated to {version}.")
        shutil.rmtree(s.new, ignore_errors=True)
        return 10
    except Exception as e:                                  # noqa: BLE001 - whatever it was, the app starts
        print(f"No update this time: {e}")
        if s.journal.exists():
            s.undo_or_stop()                                # not 10: that would try again, and download again, for ever
        return 0
    finally:
        if lock:
            lock.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Updates this folder to the newest release.")
    p.add_argument("--project", type=Path, default=Path(__file__).parent)
    p.add_argument("--url", default=URL)
    p.add_argument("--port", type=int, default=8830)
    a = p.parse_args()
    sys.exit(update(a.project.resolve(), a.url.rstrip("/"), a.port))
