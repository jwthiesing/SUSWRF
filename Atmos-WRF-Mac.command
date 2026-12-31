#!/bin/bash
# Atmos-WRF on a Mac with Apple Silicon (M1 or newer).  The model runs on the Mac's GPU, or on the
# processor if the GPU cannot run it.
# Double-click it in Finder, or in a terminal:
#
#   bash Atmos-WRF-Mac.command [options] [port]
#
#   --chase       open chase mode instead of the viewer
#   --cpu         run the model on the processor (slower)
#   --gpu         check a GPU again that did not pass before
#   --lan         let other computers on the network poll the radars
#   --no-browser  do not open the browser
#   --setup       set up and test, but do not start
#
# The first start makes runtime/venv and installs the packages; later starts skip that until a new version changes them.
# An interrupted setup goes on at the next start.
# A newer release on GitHub is installed first (update.py).  ARHTMODELVIEWER_NO_UPDATE=1 switches that off.
# Nothing is installed outside this folder.  Python and Apple's Command Line Tools have to be there already.
set -euo pipefail       # (macOS has bash 3.2: no mapfile, no flock)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SELF="$HERE/Atmos-WRF-Mac.command"
SYS="${ATMOSWRF_SYSROOT:-}"          # tests/mac_launcher.sh puts a simulated Mac here

say()  { printf '%s\n' "$*"; }
STEP="Checking this Mac" STOPPED=""
step() { STEP="$*"; printf '\n== %s\n' "$*"; }
finish() {  # on every exit: a command that failed gets a message too, not only its own error
  local code=$?
  [ "$code" -eq 0 ] || [ -n "$STOPPED" ] || printf '\nStopped during: %s\n%s\n%s\n' "$STEP" \
    "The error is above. Check your internet connection and free disk space, then start this again." \
    "If it stops here again, please report the text above." >&2
}
trap finish EXIT
stop() { STOPPED=1; printf '\nStopped: %s\n' "$1" >&2; shift; [ $# -eq 0 ] || printf '%s\n' "$@" >&2; exit 1; }

ARGS=("$@") PORT=8830 PAGE=/ BROWSER=1 SETUP_ONLY="" SERVE=() BACKEND=metal CHECK=(--if-due --quiet)
while [ $# -gt 0 ]; do
  case "$1" in
    --chase)      PAGE=/chase ;;
    --cpu)        BACKEND=cpu ;;
    --gpu)        BACKEND=metal; CHECK+=(--again) ;;
    --lan)        SERVE+=(--lan) ;;
    --no-browser) BROWSER="" ;;
    --setup)      SETUP_ONLY=1 ;;
    -h|--help)    sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *)            [[ "$1" =~ ^[0-9]+$ ]] || stop "unknown option: $1 (see --help)"
                  PORT=$1 ;;
  esac
  shift
done

# --- this Mac ------------------------------------------------------------------------------------------------------
[ "$(uname -s)" = Darwin ] || stop "this script is for a Mac." \
  "In Windows, use Atmos-WRF.cmd. On Linux with an AMD card, use Atmos-WRF-AMD.sh."
[ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ] || stop "this needs a Mac with Apple Silicon (M1 or newer)." \
  "Macs with an Intel processor are not supported."
# a terminal set to open with Rosetta: its Python and compiler would be the Intel ones
[ "$(uname -m)" = arm64 ] || exec arch -arm64 /bin/bash "$SELF" ${ARGS[@]+"${ARGS[@]}"}
unpacked() { [ -f "$HERE/$1" ] || stop "unpack the whole zip first, then start this from the unpacked folder."; }
unpacked update.py

# The CPU backend compiles the model's kernels with Apple's clang++.  Looked up as a file: without the tools,
# /usr/bin/clang++ and /usr/bin/python3 only open Apple's window that offers to install them.
dev="$(xcode-select -p 2>/dev/null || true)"
if [ -z "$dev" ] || ! { [ -x "$dev/usr/bin/clang++" ] || [ -x "$dev/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++" ]; }; then
  stop "Apple's Command Line Tools are not installed. The model needs their C++ compiler." \
    "Open Terminal and run:   xcode-select --install" "When that has finished, start this again."
fi

# a newer release first: it may know more about this Mac.  On any error, this version goes on
if [ -x "$SYS/usr/bin/python3" ]; then
  updated=0; "$SYS/usr/bin/python3" "$HERE/update.py" --port "$PORT" || updated=$?
  if [ "$updated" -eq 10 ]; then exec /bin/bash "$SELF" ${ARGS[@]+"${ARGS[@]}"}; fi
  [ "$updated" -ne 20 ] || stop "the update is not finished (see above)."
fi
# there only while files are being swapped: never start on half of each version
[ ! -e "$HERE/.update/journal.txt" ] || stop "the last update was cut off. Start this again to put the previous version back."
unpacked arhtmodelviewer/__init__.py        # (only now: an update that was cut off is put back first)

# --- Python packages -----------------------------------------------------------------------------------------------
RT="$HERE/runtime"; VENV="$RT/venv"; PY="$VENV/bin/python"
[ ! -e "$VENV/Scripts" ] || stop "this folder was already set up in Windows." "Unpack the zip again in a new folder."
mkdir -p "$RT"
exec 9>"$RT/mac-setup.lock"
held=0; lockf -s -t 0 9 2>/dev/null || held=$?      # (an older macOS cannot lock this way: it goes on without)
[ "$held" -ne 75 ] || stop "another Atmos-WRF setup is running in this folder."

unset PYTHONPATH PYTHONHOME; export PYTHONNOUSERSITE=1 PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR="$RT/cache/pip" ARHTMODELVIEWER_BACKEND=cpu
cd "$HERE"

fits() { "$1" -c 'import platform, sys; sys.exit(not ((3, 12) <= sys.version_info[:2] <= (3, 14) and platform.machine() == "arm64"))' 2>/dev/null; }
find_python() {     # 3.13 first: the version the packages in constraints.txt were tested with
  local v p
  for v in 3.13 3.12 3.14 3; do
    for p in "$(command -v "python$v" || true)" "$SYS/opt/homebrew/bin/python$v" "$SYS/usr/local/bin/python$v" \
             "$SYS/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
      if [ -n "$p" ] && [ -x "$p" ] && fits "$p"; then printf '%s\n' "$p"; return 0; fi
    done
  done
  return 1
}

# The processor version's packages, without the compiler (Apple's is used).  The two libraries of ecCodes are packages of their own on a Mac:
# their versions stand here, since a change of constraints.txt makes every Windows and AMD computer run its setup again.
wanted=(certifi eccodeslib==2.50.2.38 eckitlib==2.5.1.38)
while IFS= read -r line; do wanted+=("$line"); done < <(tr -d '\r' < requirements-cpu.txt | grep -vE '^ *(#|$|ziglang)')
installed() {       # every package there, each at its version in constraints.txt
  "$PY" - constraints.txt "${wanted[@]}" <<'PYTHON'
import re, sys
from importlib.metadata import distributions
def name(s): return re.sub(r"[-_.]+", "-", s).lower()
have = {name(d.metadata["Name"]): d.version for d in distributions() if d.metadata["Name"]}
with open(sys.argv[1], encoding="utf-8") as f:
    lines = [x.strip() for x in f] + sys.argv[2:]
pins = dict(x.split("==") for x in lines if "==" in x and not x.startswith("#"))
pins = {name(k): v for k, v in pins.items()}
missing = [x for x in sys.argv[2:] if name(x.split("==")[0]) not in have]
sys.exit(bool(missing or [k for k, v in have.items() if pins.get(k, v) != v]))
PYTHON
}

PART="$RT/mac-setup.part"           # there from the start of a setup until its test has passed
new=""; "$PY" -m pip --version >/dev/null 2>&1 || new=1     # none yet, cut off halfway, or its Python is gone
if [ -n "$new" ] || [ -e "$PART" ] || ! installed; then
  base=""
  if [ -n "$new" ]; then
    base="$(find_python)" || stop "the model needs Python 3.12, 3.13 or 3.14 for Apple Silicon, and this Mac has none." \
      "Install Python 3.13 from https://www.python.org/downloads/macos/ and start this again."
  fi
  : > "$PART"
  if [ -n "$new" ]; then
    step "Python environment (runtime/venv)"
    say "Using $base"
    rm -rf "$VENV"
    "$base" -m venv "$VENV"
  fi
  step "ArWen and its packages"
  "$PY" -m pip install -c constraints.txt "${wanted[@]}"
  step "Testing the processor version (compiles a first kernel)"
  "$PY" -m arhtmodelviewer.cpu.selftest
  rm -f "$PART"
fi
if [ ! -d "$RT/tables/thompson" ]; then    # (made here, not downloaded; without them a run takes Milbrandt-Yau and says so)
  step "Thompson microphysics tables (made once: about half a minute, 380 MB)"
  "$PY" -m arhtmodelviewer.maketables || say "The tables were not made. Atmos-WRF works without them, and the next start tries again."
fi
online() {          # asked once; without internet the optional downloads below wait for another start, not for their time to run out
  [ -n "${ONLINE:-}" ] || { if curl -s -o /dev/null --max-time 6 https://raw.githubusercontent.com/; then ONLINE=yes; else ONLINE=no; fi; }
  [ "$ONLINE" = yes ] || { [ -n "${TOLD:-}" ] || { TOLD=1; say "" "No internet connection: some optional tables are left for the next start."; }; return 1; }
}
if [ ! -f "$RT/tables/ishmael/ishmael-qi-qr.bin" ] && online; then
  step "Jensen-ISHMAEL microphysics tables (downloaded once, 76 MB)"
  "$PY" -m arhtmodelviewer.wrf_tables_mac || say "Atmos-WRF works without them, and the next start tries again."
fi
if [ ! -f "$RT/home/.gpuwm/tables/cam3/.complete" ] && online; then
  step "CAM radiation tables, for one of the physics suites (downloaded once, 20 MB)"
  if "$PY" -m arhtmodelviewer.cam3_mac; then touch "$RT/home/.gpuwm/tables/cam3/.complete"
  else say "Atmos-WRF works without them, and the next start tries again."; fi
fi
if [ ! -f "$RT/home/.gpuwm/wif/QNWFA_QNIFA_SIGMA_MONTHLY.dat" ] && online; then
  step "WRF's monthly aerosols for Thompson microphysics (downloaded once, 155 MB)"
  "$PY" -m arhtmodelviewer.aerosols || say "Atmos-WRF works without them, and the next start tries again."
fi
exec 9>&-

if [ -n "$SETUP_ONLY" ]; then say ""; say "Setup finished. Start with Atmos-WRF-Mac.command."; exit 0; fi
if [ "$BACKEND" = metal ]; then            # (at the first start, and after an update of macOS or the model; 0.2 s otherwise)
  step "Checking this Mac's GPU"
  say "Checking this Mac's GPU against its processor (a minute or two the first time)."
  "$PY" -m arhtmodelviewer.metal.check "${CHECK[@]}" && rc=0 || rc=$?
  case $rc in
    0) ;;
    10) say "Some of the model runs on the processor: this Mac's GPU gave wrong results there." ;;
    130) STOPPED=1; exit 130 ;;                        # (Ctrl+C)
    *) BACKEND=cpu
       say "The model cannot use this Mac's GPU (see above), so it runs on the processor, which is slower." \
         "The check runs again in a few days, or now with:   bash Atmos-WRF-Mac.command --gpu" ;;
  esac
fi
export ARHTMODELVIEWER_BACKEND="$BACKEND"
if [ "$BACKEND" = metal ]; then step "Atmos-WRF on this Mac's GPU"; else step "Atmos-WRF on this Mac's processor"; fi
say "Open http://127.0.0.1:$PORT$PAGE in your browser if it does not open by itself."
say "Keep this window open while you use the app. Close it to stop."
if [ -n "$BROWSER" ]; then
  # From here and not from the server, which gives itself another home folder: a browser started with that one
  # would not find your keychain.
  ( for _ in $(seq 120); do
      kill -0 $$ 2>/dev/null || exit 0        # ($$ is the server, after exec)
      if curl -s -o /dev/null --noproxy '*' "http://127.0.0.1:$PORT/"; then open "http://127.0.0.1:$PORT$PAGE"; exit 0; fi
      sleep 0.5
    done ) &
fi
exec "$PY" -m arhtmodelviewer serve "$PORT" --no-browser --backend "$BACKEND" ${SERVE[@]+"${SERVE[@]}"}
