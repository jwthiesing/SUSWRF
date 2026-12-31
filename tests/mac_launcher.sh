#!/usr/bin/env bash
# Atmos-WRF-Mac.command on simulated Macs: nothing is downloaded or installed.  On a Mac:
#   bash tests/mac_launcher.sh
# Every program that would change the Mac or go online (python, pip, open ...) is a stand-in that writes down its call.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ALL="$(mktemp -d)"; trap 'rm -rf "$ALL"' EXIT
REAL_PY="$(command -v python3)"; export REAL_PY
passed=0 failed=0 APP=app

stub() { mkdir -p "$(dirname "$T/$1")"; printf '#!/bin/bash\necho "%s $*" >> "$T/log"\n%s\n' "${1##*/}" "${2:-}" > "$T/$1"; chmod +x "$T/$1"; }
mac() {     # a new simulated Mac with the Command Line Tools and Python 3.13, and the app never set up
  T="$(mktemp -d "$ALL/mac.XXXX")"; export T
  mkdir -p "$T/bin" "$T/sys" "$T/app/arhtmodelviewer"; : > "$T/log"
  cp -p "$REPO/Atmos-WRF-Mac.command" "$REPO/requirements-cpu.txt" "$REPO/constraints.txt" "$REPO/update.py" "$T/app/"
  : > "$T/app/arhtmodelviewer/__init__.py"
  echo Darwin > "$T/system"; echo arm64 > "$T/machine"; echo 1 > "$T/silicon"; echo ok > "$T/fits"
  stub bin/uname 'case "$1" in -s) cat "$T/system";; *) cat "$T/machine";; esac'
  stub bin/sysctl 'cat "$T/silicon"'
  stub bin/arch 'echo arm64 > "$T/machine"; shift; exec "$@"'
  stub bin/xcode-select '[ "$1" = -p ] && [ -d "$T/tools" ] && echo "$T/tools"'
  stub tools/usr/bin/clang++
  stub bin/open; stub bin/curl; stub bin/sleep
  stub sys/usr/bin/python3 'code=$(cat "$T/update" 2>/dev/null); rm -f "$T/update"; exit "${code:-0}"'
  stub venv-python 'case "$*" in
    "- "*) [ -f "$T/packages" ];;
    *"pip install"*) [ ! -f "$T/pipfails" ] && : > "$T/packages";;
    *maketables*) [ ! -f "$T/tablesfail" ] && mkdir -p runtime/tables/thompson;;
    *wrf_tables_mac*) mkdir -p runtime/tables/ishmael && : > runtime/tables/ishmael/ishmael-qi-qr.bin;;
    *cam3_mac*) mkdir -p runtime/home/.gpuwm/tables/cam3;;
    *aerosols*) mkdir -p runtime/home/.gpuwm/wif && : > runtime/home/.gpuwm/wif/QNWFA_QNIFA_SIGMA_MONTHLY.dat;;
    *selftest*) [ ! -f "$T/testfails" ];;
    *metal.check*) echo "  check env: $ARHTMODELVIEWER_BACKEND" >> "$T/log"; exit "$(cat "$T/gpu" 2>/dev/null || echo 0)";;
    *serve*) echo "  env: $ARHTMODELVIEWER_BACKEND" >> "$T/log"; /bin/sleep 0.3;;
  esac'
  local p; for p in python3 python3.12 python3.14; do stub "bin/$p" 'exit 1'; done
  python bin/python3.13
}
python() { stub "$1" 'case "$*" in "-c "*) [ "$(cat "$T/fits")" = ok ];; "-m venv "*) mkdir -p "$3/bin"; cp "$T/venv-python" "$3/bin/python";; esac'; }
run() {
  : > "$T/log"
  OUT="$(PATH="$T/bin:/usr/bin:/bin" ATMOSWRF_SYSROOT="$T/sys" "$T/$APP/Atmos-WRF-Mac.command" "$@" 2>&1 </dev/null)"; CODE=$?
}
t() { NAME="$1"; }
ok() { if "${@:2}"; then passed=$((passed + 1)); else failed=$((failed + 1)); printf 'FAIL %s: %s\n--- output (exit %s)\n%s\n--- calls\n%s\n' "$NAME" "$1" "$CODE" "$OUT" "$(cat "$T/log")"; fi; }
says() { grep -qF -- "$1" <<<"$OUT"; }
did() { grep -qF -- "$1" "$T/log"; }
not() { ! "$@"; }
code() { [ "$CODE" -eq "$1" ]; }

t "first start"; mac; run
ok "exits well" code 0
ok "makes the environment" did "python3.13 -m venv $(cd "$T/app" && pwd -P)/runtime/venv"
ok "installs the processor version's packages" did "pip install -c constraints.txt certifi eccodeslib==2.50.2.38 eckitlib==2.5.1.38 $(tr -d '\r' < "$REPO/requirements-cpu.txt" | grep '^gpuwm==') $(tr -d '\r' < "$REPO/requirements-cpu.txt" | grep '^eccodes==') $(tr -d '\r' < "$REPO/requirements-cpu.txt" | grep '^netCDF4==')"
ok "without the compiler" not did "ziglang"; ok "with the HRRR decoder" did "eccodes"
ok "tests the processor version" did "arhtmodelviewer.cpu.selftest"
ok "makes the Thompson tables" did "arhtmodelviewer.maketables"; ok "fetches ISHMAEL's" did "arhtmodelviewer.wrf_tables_mac"; ok "and the aerosols" did "arhtmodelviewer.aerosols"; ok "and the CAM tables" did "arhtmodelviewer.cam3_mac"
ok "checks the GPU" did "metal.check --if-due --quiet"
ok "starts the viewer on the GPU" did "serve 8830 --no-browser --backend metal"; ok "for child processes too" did "  env: metal"
ok "opens the browser" did "open http://127.0.0.1:8830/"
t "no internet"; mac; stub bin/curl 'exit 6'; run
ok "starts" did "serve 8830"; ok "says so once" [ "$(grep -c 'No internet connection' <<<"$OUT")" = 1 ]
ok "does not wait for the downloads" not did "wrf_tables_mac"; ok "nor the aerosols" not did "arhtmodelviewer.aerosols"; ok "makes its own tables" did "maketables"
t "first start"; mac; run
run 8841 --lan --chase
ok "second start installs nothing" not did "pip install"; ok "nor makes the tables again" not did "maketables"; ok "nor fetches ISHMAEL's" not did "wrf_tables_mac"; ok "nor the aerosols" not did "arhtmodelviewer.aerosols"; ok "and does not test again" not did "selftest"
ok "passes the port and --lan on" did "serve 8841 --no-browser --backend metal --lan"; ok "opens chase mode" did "open http://127.0.0.1:8841/chase"
t "--cpu"; mac; run --cpu; ok "runs the model on the processor" did "serve 8830 --no-browser --backend cpu"; ok "for child processes too" did "  env: cpu"; ok "checks no GPU" not did "metal.check"
t "a GPU that fails"; for c in 1 2 134 139; do mac; echo $c > "$T/gpu"; run; ok "($c) runs on the processor" did "serve 8830 --no-browser --backend cpu"; ok "($c) for child processes too" did "  env: cpu"; ok "($c) says so" says "runs on the processor"; done
rm "$T/gpu"; run --gpu; ok "--gpu checks it again" did "metal.check --if-due --quiet --again"; ok "and uses it" did "--backend metal"
t "a kernel that is wrong"; mac; echo 10 > "$T/gpu"; run; ok "stays on the GPU" did "--backend metal"; ok "says so" says "Some of the model runs on the processor"
t "options"; mac
run --no-browser; ok "--no-browser opens none" not did "open "; ok "but starts" did "serve"
run --setup; ok "--setup does not start" not did "serve"; ok "and says it is done" says "Setup finished"
rm "$T/packages"; run; ok "changed packages are installed" did "pip install"; ok "in the same environment" not did "-m venv"

t "interrupted setup"; mac; : > "$T/pipfails"; run
ok "stops" not code 0; ok "does not start" not did "serve"; ok "names the step" says "Stopped during: ArWen and its packages"
rm "$T/pipfails"; run; ok "goes on next time" did "serve"
t "the test fails"; mac; : > "$T/testfails"; run; ok "does not start" not did "serve"
run; ok "is tested again" did "selftest"; rm "$T/testfails"; run; ok "starts once it works" did "serve"

t "tables that fail"; mac; : > "$T/tablesfail"; run; ok "starts all the same" did "serve"; ok "says so" says "tables were not made"
rm "$T/tablesfail"; run; ok "tries again" did "maketables"

t "no Command Line Tools"; mac; rm -r "$T/tools"; run
ok "stops" code 1; ok "says the command" says "xcode-select --install"; ok "does not run it" not did "xcode-select --install"
ok "does not touch Apple's python3" not did "python3"; ok "installs nothing" not did "pip"
t "Xcode instead"; mac; rm -r "$T/tools"; stub "tools/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"; run; ok "is fine too" did "serve"
t "Intel Mac"; mac; echo x86_64 > "$T/machine"; echo 0 > "$T/silicon"; run; ok "is refused" says "Apple Silicon"; ok "installs nothing" not did "pip"
t "terminal in Rosetta"; mac; echo x86_64 > "$T/machine"; run 8841; ok "starts again as arm64" did "arch -arm64"; ok "with the same options" did "serve 8841"
t "Linux"; mac; echo Linux > "$T/system"; run; ok "names the right script" says "Atmos-WRF-AMD.sh"
t "no suitable Python"; mac; echo no > "$T/fits"; run; ok "says where to get it" says "python.org"; ok "installs nothing" not did "pip install"
t "Homebrew's Python, not in PATH"; mac; rm "$T/bin/python3.13"; python sys/opt/homebrew/bin/python3.13; run; ok "is found" did "serve"
t "spaces in the folder"; mac; mv "$T/app" "$T/my app"; APP="my app"; run; APP=app; ok "starts" did "serve"

t "a newer version"; mac; echo 10 > "$T/update"; run 8841 --lan
ok "starts again on it" test "$(grep -c update.py "$T/log")" -eq 2; ok "with the same options" did "serve 8841 --no-browser --backend metal --lan"
ok "asks about the port in use" did "update.py --port 8841"
t "half updated"; mac; echo 20 > "$T/update"; run; ok "stops" code 1; ok "does not start" not did "serve"
t "the updater is killed halfway"; mac; echo 137 > "$T/update"; mkdir "$T/app/.update"; : > "$T/app/.update/journal.txt"; run
ok "does not start on half a version" not did "serve"; ok "says so" says "the last update was cut off"
t "the updater breaks"; mac; echo 1 > "$T/update"; run; ok "starts anyway" did "serve"
t "folder set up in Windows"; mac; mkdir -p "$T/app/runtime/venv/Scripts"; run; ok "is refused" says "set up in Windows"
t "wrong option"; mac; run --lna; ok "is refused" says "unknown option"
run --help; ok "help lists --chase" says "--chase"; ok "help shows no code" not says "pipefail"

t "the package check"; mac; run; mkdir -p "$T/site"      # the real check, on made-up package lists
check() { sed -n "/<<'PYTHON'/,/^PYTHON/p" "$REPO/Atmos-WRF-Mac.command" | sed '1d;$d' > "$T/check.py"
  rm -rf "$T/site"; local p; for p in "$@"; do mkdir -p "$T/site/${p%==*}.dist-info"; printf 'Name: %s\nVersion: %s\n' "${p%==*}" "${p#*==}" > "$T/site/${p%==*}.dist-info/METADATA"; done
  printf '# x\nmy-core==2.0\nnumpy==1.5\n' > "$T/pins"
  "$REAL_PY" -S -c 'import sys; sys.path[:] = [p for p in sys.path if "site-packages" not in p] + [sys.argv[2]]; f = sys.argv[1]; sys.argv = sys.argv[2:]; exec(open(f).read())' "$T/check.py" "$T/site" "$T/pins" certifi my-core==2.0; }
ok "passes a full set" check certifi==9 My_Core==2.0 numpy==1.5 other==1
ok "sees a missing one" not check My_Core==2.0
ok "sees another version" not check certifi==9 My_Core==1.9
ok "also of what those need" not check certifi==9 My_Core==2.0 numpy==1.4

echo "mac launcher: $passed passed, $failed failed"; [ "$failed" -eq 0 ]
