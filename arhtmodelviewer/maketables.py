"""Make the Thompson lookup tables (mp_physics 8 and 28; with --hail 38's) on this machine: nothing is downloaded.

    python -m arhtmodelviewer.maketables            into GPUWM_THOMPSON_TABLE_ROOT (runtime/tables/thompson); half a minute, 380 MB
    python -m arhtmodelviewer.maketables --hail     38's into GPUWM_THOMPSON_HAIL_TABLE_ROOT (runtime/tables/thompson-wrf461-hail);
                                              a minute on 4 cores, 980 MB, 675 MB where the classic set is there to link to
    python -m arhtmodelviewer.maketables --check    only says whether they are there and right (exit code 1: not); --hail --check 38's

The four files of the classic scheme come from ArWen's own generator (``gpuwm.table_kernels``), which runs here as it does on a
card and gives the same bytes: every file is held to ArWen's size and SHA-256 pins for a set made this way.  The fifth, the
aerosol-aware scheme's ``CCN_ACTIVATE.BIN``, is data (a parcel model's output that WRF ships): it is copied from the installed
``gpuwm-data`` package, pinned too.  On Windows Setup.cmd downloads WRF's own files instead (tables.py), which are kept here.

The hail-aware set (2-moment graupel and hail) comes from the same generator, and its bytes are WRF's own: the pins are those a
download or the Linux build would be held to.  Three of its four files are the classic set's, byte for byte.

A set is made in a folder beside the root and takes its place in one rename when every file is right, so a run finds all of
it or none; what a stopped run left is removed by the next.
"""
from __future__ import annotations

import argparse
import contextlib
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import arhtmodelviewer  # noqa: F401  -- names the table root, and picks the backend

SET = "wrf_461"
HAIL_SET = "wrf_461_hail"
WORK = ".making-"


def root() -> Path:
    return Path(os.environ["GPUWM_THOMPSON_TABLE_ROOT"])


def hail_root() -> Path:
    return Path(os.environ["GPUWM_THOMPSON_HAIL_TABLE_ROOT"])


def fault(folder: Path) -> str | None:
    """What is wrong with the set in ``folder``, by checksum; None when a run can take it (this machine's or WRF's own)."""
    from gpuwm.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS
    from gpuwm.core.thompson_contract import CLASSIC_TABLE_ASSETS
    return _fault(folder, (*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS))     # (the marker picks the pins)


def hail_fault(folder: Path) -> str | None:
    """The same for the hail-aware set (mp_physics 38)."""
    from gpuwm.core.thompson_contract import HAIL_TABLE_ASSETS
    return _fault(folder, HAIL_TABLE_ASSETS)


def _fault(folder: Path, assets) -> str | None:
    from gpuwm.core.thompson_contract import validate_table_assets
    try:
        validate_table_assets(folder, assets)
    except (OSError, ValueError) as e:
        return str(e).split("; run ")[0]
    return None


def _make(work: Path) -> None:
    from gpuwm import table_kernels
    from gpuwm.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS
    from gpuwm.core.thompson_contract import CARD_TABLE_ASSETS, CARD_TABLE_MARKER, CARD_TABLE_SET_ID
    from gpuwm.physics_compat import packaged_thompson_table_root

    table_kernels.build(SET, work)
    for asset in AEROSOL_TABLE_ASSETS:
        shutil.copyfile(Path(packaged_thompson_table_root()) / asset.filename, work / asset.filename)
    (work / CARD_TABLE_MARKER).write_text(json.dumps({
        "schema": 1, "table_set": CARD_TABLE_SET_ID, "made_by": "gpuwm.table_kernels, by arhtmodelviewer.maketables",
        "assets": [{"filename": a.filename, "bytes": a.bytes, "sha256": a.sha256} for a in CARD_TABLE_ASSETS]}, indent=2) + "\n",
        encoding="utf-8")


def _make_hail(work: Path) -> None:
    from gpuwm import table_kernels
    table_kernels.build(HAIL_SET, work)
    _link_same(work, root())


def _link_same(work: Path, classic: Path) -> None:
    """The files of ``work`` that ``classic`` has too, byte for byte, become links to those (ArWen does the same)."""
    for made in work.iterdir():
        have, link = classic / made.name, made.with_name(made.name + ".link")
        if have.is_file() and filecmp.cmp(made, have, shallow=False):
            with contextlib.suppress(OSError):                # (a disk that cannot link keeps the copy)
                os.link(have, link)
                os.replace(link, made)


@contextlib.contextmanager
def _only_one(target: Path):
    """One maker at a time; the system lets go of the lock when the process ends, however it ends."""
    with open(target.parent / f".{target.name}.lock", "a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def ensure_hail(target: Path | None = None) -> bool:
    """:func:`ensure` for the hail-aware set."""
    return ensure(target or hail_root(), _make_hail, hail_fault, _hail_names, 2e9)


def ensure(target: Path | None = None, make=_make, check=None, names=None, room: float = 1e9) -> bool:
    """The tables in ``target``, made if they are not there or not right.  True when it made them."""
    target = Path(target or root())
    check = check or fault
    target.parent.mkdir(parents=True, exist_ok=True)
    with _only_one(target):
        why = check(target)
        if why is None:
            return False
        ours = (names or _names)()
        others = sorted(p.name for p in target.iterdir() if p.name not in ours) if target.is_dir() else []
        if others:
            raise RuntimeError(f"{target} holds other files ({', '.join(others[:3])}): it is left as it is")
        for left in target.parent.glob(f".{target.name}{WORK}*"):
            shutil.rmtree(left, ignore_errors=True)
        if shutil.disk_usage(target.parent).free < room:
            raise RuntimeError(f"not enough room on the disk of {target.parent}: the tables need {room / 1e9:.0f} GB while they are made")
        work = Path(tempfile.mkdtemp(prefix=f".{target.name}{WORK}", dir=target.parent))
        try:
            new, old = work / "new", work / "old"
            new.mkdir()
            make(new)
            why = check(new)
            if why is not None:
                raise RuntimeError(f"the tables made here are not the known ones: {why}")
            if target.exists():
                target.rename(old)
            new.rename(target)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return True


def _names() -> set:
    from gpuwm.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS
    from gpuwm.core.thompson_contract import CARD_TABLE_ASSETS, CARD_TABLE_MARKER
    return {a.filename for a in (*CARD_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS)} | {CARD_TABLE_MARKER, "MANIFEST.sha256", ".DS_Store"}


def _hail_names() -> set:
    from gpuwm.core.thompson_contract import HAIL_TABLE_ASSETS
    return {a.filename for a in HAIL_TABLE_ASSETS} | {"hail-build.log", "source-build-receipt.json", "MANIFEST.sha256", ".DS_Store"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arhtmodelviewer.maketables", description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only say whether the tables are there and right")
    ap.add_argument("--hail", action="store_true", help="the set of Thompson with 2-moment graupel and hail (mp_physics 38)")
    args = ap.parse_args(argv)
    what, where = ("Thompson hail-aware", hail_root()) if args.hail else ("Thompson", root())
    if args.check:
        why = (hail_fault if args.hail else fault)(where)
        print(f"{what} tables: {why or f'right, in {where}'}")
        return 1 if why else 0
    from . import backend
    if backend.on_metal():                       # the tables are binary64, which an Apple GPU does not have
        return subprocess.run([sys.executable, "-m", "arhtmodelviewer.maketables", *(["--hail"] if args.hail else [])],
                              env={**os.environ, backend.ENV: "cpu"}).returncode
    try:
        print(f"{what} microphysics tables -> {where}", flush=True)
        print("made and checked" if (ensure_hail if args.hail else ensure)() else "already there and right", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"the {what} tables were not made: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
