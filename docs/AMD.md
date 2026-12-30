# Atmos-WRF on an AMD graphics card

| Your system | What runs the model | Status |
|---|---|---|
| Windows, started with `Atmos-WRF.cmd` | The processor (CPU) | Works, much slower than an NVIDIA card |
| Windows 11 with WSL2 | The AMD card, through ROCm | Experimental, not yet tried on a real card |
| Linux (x86_64) | The AMD card, through ROCm | Experimental, not yet tried on a real card |

This page is about AMD graphics cards. An AMD Ryzen processor with an NVIDIA card needs nothing special.

## Windows: run on the processor

The model's GPU code goes through CuPy, and CuPy has no AMD build for Windows. Atmos-WRF therefore uses the CPU.

You need a processor with 8 or more cores and AVX2, and 16 GB of memory.

1. Unpack the zip to a short path, for example `C:\Atmos-WRF`.
2. Run `Atmos-WRF.cmd`. The first start runs the setup, which downloads about 0.4 GB.
3. Use a 2-3 km grid. The first run also spends a few minutes compiling the model.

The physics suites are not used on the CPU. A run takes the built-in core instead.

## WSL2 or Linux: run on the AMD card

### The quick way: one script

On Ubuntu 24.04, or Ubuntu 24.04 in WSL2, `Atmos-WRF-AMD.sh` does steps 2 to 6 below. It is new and has only been
tried with simulated cards.

1. **WSL2 only:** in Windows, install AMD's newest Adrenalin driver. Then run `wsl --install -d Ubuntu-24.04` in
   PowerShell, restart if it asks, and open Ubuntu.
2. Download the source code zip of the [newest release][newest] and unpack it in your Linux home folder, not under
   `/mnt/c`.
3. In that folder, run `bash Atmos-WRF-AMD.sh`.

It checks the card and asks before it installs ROCm, which is a 6 GB download and takes 20 GB on disk. Linux wants
your password for that. Then it builds CuPy, which can take a long time, and runs ArWen's test of the card. It does
not start Atmos-WRF if that test fails, except for two parts: reading the card's temperature and load, and, in WSL2,
pinned memory that Windows refuses. Without pinned memory some physics options may fail.

Run the same command to start it again later. If it stops, run it again: it goes on from the step that failed.

Each start also installs a newer SUS-WRF release if there is one. Your saved runs, setups and imported files are kept.
To switch that off, run `export ARHTMODELVIEWER_NO_UPDATE=1` first.

| Option | What it does |
|---|---|
| `--card 1` | Uses another card from the list it prints |
| `--check` | Tests the card again |
| `--setup` | Sets up without starting |

On other Linux versions, install ROCm 7.2.4 and Python 3.12, 3.13 or 3.14 yourself. The script does the rest.

### Before you start by hand

Expect to troubleshoot. ArWen, the model core, has been run by its authors on one AMD card, a data-center MI300X
on Linux. Its guide does not cover WSL. Nobody has reported running Atmos-WRF itself on an AMD card yet.

### 1. Check your card and system

- **WSL2:** Windows 11 and a card in AMD's [WSL support matrix][wsl-matrix]. For ROCm 7.2.1 that is the RX 9070 and
  9060 series, the RX 7900, 7800 XT and 7700 series, and some Radeon PRO cards.
- **Linux:** a card in AMD's ROCm support list for your distribution.
- **Ubuntu 24.04.** Its Python 3.12 works. Ubuntu 22.04's own Python 3.10 is too old: the model needs 3.11 or newer.

### 2. Install ROCm 7.2

**Linux:** follow AMD's [ROCm quick start][rocm-quick].

**WSL2:**

1. In Windows, install AMD's Adrenalin driver for WSL2. AMD's [WSL guide][wsl-guide] links the right version.
2. In PowerShell, install Ubuntu with `wsl --install -d Ubuntu-24.04`.
3. Inside Ubuntu, install ROCm with the [ROCm quick start][rocm-quick].
4. Install `librocdxg` 1.2.0, which connects ROCm 7.2 to the Windows driver: download `rocdxg-roct_1.2.0_amd64.deb`
   from [its releases][librocdxg] and run `sudo dpkg -i rocdxg-roct_1.2.0_amd64.deb`.
5. Run `export HSA_ENABLE_DXG_DETECTION=1`. ROCm versions before 7.13 need it.

On both systems, check the result:

```bash
rocminfo | grep -E "gfx|Marketing Name"
```

Your card must be listed. Note its `gfx` name, for example `gfx1100` for an RX 7900 XTX. Do not go on until this works.

### 3. Install Atmos-WRF

Unpack the zip in your Linux home folder, not under `/mnt/c`, and do not reuse a folder already set up in Windows.
Then, in that folder:

```bash
sudo apt install build-essential python3-venv python3-dev libeccodes-dev
python3 -m venv ~/atmoswrf-venv
. ~/atmoswrf-venv/bin/activate

export ROCM_PATH=/opt/rocm ROCM_HOME=/opt/rocm HIP_PATH=/opt/rocm
export HIPCC=/opt/rocm/bin/hipcc
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"

# CuPy, built for your ROCm. Replace gfx1100 with your card's name from step 2.
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100
pip install --no-binary=cupy "cupy==14.2.0"

pip install "gpuwm==3.1.4" "eccodes==2.50.0" "netCDF4==1.7.5"
```

`libeccodes-dev` is for reading HRRR weather data. Building CuPy takes a while.
Keep it at 14.2.0: ArWen's AMD code does not work with 14.3. Do not install `requirements.txt` here: it brings the
NVIDIA build of CuPy.

With exactly ROCm 7.0 you can skip the build and use `pip install "cupy-rocm-7-0==14.2.0"`. Do not use that package
with another ROCm version.

### 4. Test the card

```bash
export GPUWM_BACKEND=amd
gpuwm doctor --backend amd --json
```

Look for `"ok": true` at the end. If it is false, the entry in `checks` with `"ok": false` says what is wrong.

### 5. Download the microphysics tables (about 800 MB)

```bash
python -m arhtmodelviewer.tables
```

Without them the viewer still runs, but the physics suites that use Thompson microphysics fall back to the built-in
core.

### 6. Start it

```bash
python -m arhtmodelviewer serve 8830 --no-browser --backend cuda
```

`cuda` is correct here. It means "the GPU, through the installed CuPy", which is the AMD build.

Open `http://localhost:8830` in your browser. In WSL2, use the browser in Windows. The page's header should show your
card's name followed by `(ROCm)`. Start with a small, coarse run.

### Starting it again later

The settings last only as long as the terminal window. Save this as `start-amd.sh` in the Atmos-WRF folder, and start
it with `bash start-amd.sh`:

```bash
#!/usr/bin/env bash
cd "$(dirname "$0")"
. ~/atmoswrf-venv/bin/activate
export ROCM_PATH=/opt/rocm ROCM_HOME=/opt/rocm HIP_PATH=/opt/rocm
export HIPCC=/opt/rocm/bin/hipcc
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export HSA_ENABLE_DXG_DETECTION=1   # WSL2 only
python -m arhtmodelviewer serve 8830 --no-browser --backend cuda
```

## If something goes wrong

| What you see | What to do |
|---|---|
| `CUDA is the default; select --backend amd ...` | From `gpuwm` commands: run `export GPUWM_BACKEND=amd` first. From Atmos-WRF, which sets it by itself: update to the newest version. |
| `HIP does not support this linked/cooperative compiler request` | CuPy is newer than 14.2.0, which ArWen's AMD code cannot use yet. Repeat the CuPy step with `cupy==14.2.0`. |
| `hip requires ROCm CuPy` | The NVIDIA build of CuPy is installed. Run `pip list`, uninstall `cupy-cuda12x`, and repeat the CuPy step. |
| `HIP compilation needs hipcc on PATH` | The `HIPCC` and `PATH` lines from step 3 are missing in this terminal. |
| `rocminfo` lists no card (WSL2) | Check the Adrenalin version, `librocdxg` and `HSA_ENABLE_DXG_DETECTION`. |
| The doctor fails on pinned memory (WSL2) | `librocdxg` lists pinned memory as a known WSL limit. Linux itself may work. |
| The header says CPU | Start with `--backend cuda` to see the real error instead of the silent fallback. |

## Known limits

- **Results** may differ slightly from an NVIDIA card's.
- **One card only.** ArWen has not qualified AMD runs across several cards.

## Reporting a problem

Please report successes as well as failures.

- **With the script:** send your card's model and everything the script printed. If the card failed the test, also send
  `amd-test.json` and `amd-test.log`. The script prints the folder they are in.
- **Set up by hand:** send your card's model, your ROCm version, the output of `gpuwm doctor --backend amd --json`, and
  the text in the terminal.

More detail: ArWen's [AMD backend guide][arwen-amd].

[newest]: https://github.com/HoneycuttWX/SUSWRF/releases/latest
[wsl-matrix]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html
[wsl-guide]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html
[rocm-quick]: https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/quick-start.html
[librocdxg]: https://github.com/ROCm/librocdxg/releases/tag/v1.2.0
[arwen-amd]: https://github.com/recastsystems/arwen/blob/v3.1.1/docs/amd-backend.md
