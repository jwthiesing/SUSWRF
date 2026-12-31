# The model on a Mac's GPU (`arhtmodelviewer/metal/`)

The default of `Atmos-WRF-Mac.command` (`--cpu` for the processor); by hand, `python -m arhtmodelviewer serve --backend metal`. `auto` never picks it.

**When the GPU fails**: the launcher starts on the processor if the check (below) ends with anything but 0 or 10: no usable GPU, an error, a crash. After two unfinished
checks it stays there until macOS, the GPU or the model changes, or `--gpu` asks again. In a run, a `MetalError` on any thread ends the run, and a crash of the server
process ends that; `__main__.supervise` then starts the server again with `ARHTMODELVIEWER_BACKEND=cpu`, until the next start. `ARHTMODELVIEWER_DEBUG_GPU_FAULT_AT=30` tries it.

The same outward surface as `arhtmodelviewer/cpu/`: a `cupy` / `cupyx` / `cupy_backends` stand-in (`shim/`), arrays that are NumPy arrays
(`arrays.py`) and CuPy's kernel API (`kernels.py`). Different: the arrays' memory is in shared `MTLBuffer`s, and a kernel launch is GPU work that
is *encoded*, not run.

| file | job |
|---|---|
| `runtime/metal_rt.mm`, `rt.py` | C side and its ctypes face: memory pool, batches, syncs, guard, compile, launch |
| `arrays.py` | the array class; every CPU touch of an element announces itself |
| `ops.py` | plain array operations as GPU work (fill, slice assignment, copy, cast, `+ - * /`, comparisons, where, clip, ...) |
| `kernels.py` | RawModule, RawKernel, Module, ElementwiseKernel; argument packing; CPU fallback; verify mode |
| `translate.py` | the only file that knows the translator (`cu2msl.py`, `shim.metal`, `soft64.metal`); disk cache; **the one place for the numerics** (`NUMERICS`) |
| `check.py`, `verify.py`, `record.py` | the accuracy check: the storm it runs, the comparison and its tolerances, what it found on this Mac |
| `arwen.py` | two places where ArWen takes "is a NumPy array" to mean "is in host memory" |

## Batches
Launches go into one command buffer with one serial compute encoder, so they run in launch order, each seeing the memory of those before it.
Between command buffers the order is kept by hazard tracking of the buffers. A batch is committed when it has 64 launches or 64 million threads
(`mr_limits`), or when somebody waits. There is one queue; every CuPy stream is it.

## When the CPU waits
Batches are numbered. Each block of the pool remembers the last batch that **used** it and the last that may have **written** it.

| the CPU wants to | it waits for |
|---|---|
| read a block | the batch that last wrote it |
| write a block | every batch that uses it |
| make a view, look at shape / dtype / flags / `.data.ptr`, allocate | nothing |

Tracking is by address, so views, slices, raw pointers and reused memory need no rules of their own. A kernel's `const T*` argument counts as read
only, unless a cast in the kernel could have removed the `const`. Arrays named only by a table or a by-value struct are marked too.

What announces a touch (`rt.host`): `.get()`, `asnumpy`, `float()`, `int()`, `bool()`, `item`, `tolist`, printing, iteration, `in`, indexing that
copies, item assignment (target written, value read), every ufunc and NumPy function (`__array_ufunc__`, `__array_function__`), every ndarray
method by table (one the table does not know waits for *everything*; a test fails when NumPy adds one), the buffer protocol, `.ctypes`,
`__array_interface__`, `memcpy` / `memset`, `Stream` / `Device.synchronize`, Event.record.

**What no hook sees.** `np.asarray(a)` returns a plain view without asking the array, and C code holds plain addresses. This was a real fault: ArWen's
host library works out the pressure every step through `np.asarray(state.p).ctypes.data`. Two answers:
1. `patch_numpy` wraps `np.array`, `asarray`, `asanyarray`, `ascontiguousarray`, `asfortranarray` and `require`, so they wait first.
2. The **guard** (`ARHTMODELVIEWER_METAL_GUARD=1`): pages of a block in use by the GPU are made unreadable (or read-only) for the CPU. An unannounced
   touch faults, the handler waits for the GPU and the touch goes on with the right bytes. It covers plain views kept from before a launch, C code and other
   threads. `=2` also prints the Python stack. Measured cost: 53.6 -> 55.0 ms a step (64 km storm; 48.5 -> 52.5 on a smaller one). **I recommend leaving it on.** Limits: a system call given such an
   address (`readinto`, a file write) fails with EFAULT instead of faulting; it installs SIGSEGV / SIGBUS handlers and passes on faults that are not its own.

## Counting syncs
`rt.stats()`: launches, commits, waits, faults (guard), bytes, GPU microseconds. `ARHTMODELVIEWER_METAL_WAITS=1` keeps `rt.WAITS`, each wait by caller.
`ARHTMODELVIEWER_METAL_SYNC=1` waits after each launch: if a wrong result stays wrong, it is a kernel, not a missed wait.

## Plain operations between kernels
`ops.py` sends one to the GPU when the CPU would have to wait for an operand, or from 131,072 elements up; else NumPy is faster. Results have NumPy's own
bits, except that subnormals flush to zero, `power`, `exp`, `log` are Metal's precise ones (tests allow 1-2e-6 relative), and float32 matrix products and
means of blocks of up to 64 add in another order. Also here: `max`, `min`, `all`, `any`, `concatenate`, `stack`, `roll`, copying `reshape` / `ravel`. Left to NumPy,
with a wait: binary64, sums and long means, integer division, float-to-integer casts, operands that overlap. `ops.DONE` / `ops.LEFT` count both.
`power`, `exp` and `log` (`ops.INEXACT`), whose last digits are not NumPy's, always go to the GPU, so that a run repeats exactly.

An `ElementwiseKernel` becomes a generated CUDA kernel, translated like any other. binary64 in its arrays or text keeps it on the CPU.

## Memory
NumPy allocates from the pool through its own allocator interface (NEP 49), only inside the stand-in's calls (`with POOL:`): host arrays stay out. Slabs
of 64 MB, own buffers from 8 MB. A freed block that the GPU still uses goes to nobody until its batch is done, except as the output of a later GPU
operation (`gpu_placed`), which launch order makes safe. Over 256 MB of such memory, the next allocation waits. Large arrays start on different cache lines,
as the CPU backend's do.

## Launching
Arguments go into one struct: grid, block, then the kernel's own, addresses in the GPU's form.
- **Addresses in tables** (64-bit integer arrays, `T* const*`, tables of tables) and in **by-value structs** (also when the struct arrives as plain bytes)
  are rewritten, tables in a copy. An address that is not in the pool refuses the launch, which then runs on the CPU: on the GPU it would write
  nowhere and raise nothing. Recognised by value: a 64-bit number inside a live block counts as an address; one from 4 GB to 2^47 that is in no block refuses.
- **Module variables** a kernel writes: one block a module. All kernels that use them run on the same side; a launch that cannot raises.
- **Shared memory over 32 KB**: a second translation keeps it in device memory, one slice a block.
- **Math mode**: safe. A module's own with `RawModule.metal_math`, or `ARHTMODELVIEWER_METAL_MATH="kernel=1"`.
- **Switches**: a kernel's `int` arguments of 0 to 8 (`boundary_x`, `moist`, `vorder`) go into the text as constants, one build for each set of values met, up to 24
  a kernel; not an argument the kernel writes to. A build that fails is a warning, and the one that reads them runs. `ARHTMODELVIEWER_METAL_SWITCHES=0` turns it off.
- **Nothing to do** (`kernels.IDLE`): sixth-order filtering of strength 0 (every grid under 2 km) is not launched.
- **No calls**: every helper is inlined (`always_inline` over the whole text, `CC_NOINLINE=none`), and a function that calls itself does not translate. Kernels with real
  calls gave wrong results now and then while other programs used the GPU (`ysu_column`: 151 of 5,100 replays with helpers out of line, 0 of 4,966 without). Why is not known. Do not run a kernel with calls (`CC_NOINLINE=ref`) on a Mac in use: a replay under load once ended in a GPU address fault, and macOS restarted the GPU under every program.
- **soft64**: a kernel that still computes in binary64 runs in software words; it is logged and listed in `kernels.SOFT64` and `report()`.
- A GPU error raises `MetalError` at the next wait.

**CPU fallback**: a kernel that does not translate, or a launch that cannot go (memory outside the pool, block too large), waits for its arrays and
runs the CPU backend's build over the same memory. `kernels.report()` says which and why; a kernel the translator or Metal's compiler refuses is a warning in the log and in
`kernels.REFUSED`. `tests/test_metal.py` compiles all of ArWen's kernels and fails when one is refused that `tests/metal_refused.txt` does not list. New there with everything inlined:
`flg_stream_driver` (radiation the viewer does not offer), which crashes Apple's compiler. `KEEP_ON_CPU`: subnormal self-tests, `rls_radconst`, `noah_column` in its five forms (below),
`ysu_column_topo` and `ysu_column_bep` (not yet run on a shared GPU). `ysu_column` itself is back on the GPU: without calls, 0 of 31,376 replays were wrong while three other programs used it, and 127 storms of 40 steps, five at a time or beside the game, equalled one run alone.

**Tables a module's owner fills** (`get_global`; Noah-MP's canopy, `k_vegeflux_masked`): the values go into the GPU's text when the kernel is made, and it is made again if they
change (`translate.with_tables`, `Function._refilled`). A table whose text means binary64, or with values binary32 does not have, keeps its kernel on the processor.

**RUC and Noah-MP soil** run on the GPU. RUC needed `float&` arguments that are words of device memory (copied in and out around the call, `cu2msl.finish`) and a 64-bit
`atomicMin` (two halves; the lower one, which only goes into an error's text, can be another failing column's). Noah-MP's radiation needed lists of a thread's own arrays.
In deep snow RUC is very sensitive: a last digit in its input moves a few surface values by as much as they are large, on the processor too.

**Verify** (`ARHTMODELVIEWER_METAL_VERIFY=1`): every launch on both, from the same inputs and the same binary32 text, the CPU's result kept; `kernels.VERIFIED`, with
each field's errors.

## The accuracy check
    python -m arhtmodelviewer.metal.check              exit code 0 passed, 10 a kernel is wrong, 2 it did not finish
      --if-due (0.2 s when it is not)   --again (with it: also after two unfinished ones)   --show   --quiet   --suite ID   --fault KERNEL:FIELD:skip|scale

Why: Apple's compiler comes with macOS, and it (or our translation) can give wrong results without a word, as it did for Noah (next section).

**What runs.** Two storms of 48 km on a 2 km grid, stepped as `sim._run` does: Milbrandt-Yau (what the app uses) to 25 min with a radar, map frames, the 3-D cloud and
a tornado zoom; Morrison to 20 min with a fire, the lift that keeps storms alive, and a heat source and a bubble as starts. In each part (first steps, grown, zoom) the
first two launches of each kernel text run on the GPU and on the processor from the same inputs and the same binary32 text; a text that first shows up while the storm
grows is checked once. Reached on ArWen 3.1.2: 102 kernels. About 65 s with 2 processor threads; about 2 min the first time, when the processor's builds have to be compiled.

**What it compares.** Each array a kernel is given, on its own. NaN, infinity and whole-number differences always fail, as do bytes changed outside the arrays.

**Memory.** The check and every test end themselves at a quarter of the computer's memory (4 to 16 GB; `ARHT_MEMORY_GB` sets another limit), or when the computer has less than 12 % left (`memguard.py`). Heavy ones wait for each other. A launch is saved one copy a memory block, however many addresses lead into it: a copy from each address came to 9.2 GB for one launch of a RUC suite, and the check holds about six.

| measure (`verify.py`) | fails over | largest seen where rounding decides nothing |
|---|---|---|
| largest error / field's largest value | 1e-4 | 1.9e-5 (`milbrandt2_cold` NN, `wrf_calc_n2` bn2) |
| largest error of a level / that level's largest value | 1e-2 | 9e-4 (`wrf_tke_km` xkhv, a level far below the peak) |
| rms error / rms of what the launch changed, if the rms error is over 2e-6 of the field too | 1e-2 | 5e-6. Without that condition 1.4: a launch that changes a field by less than its rounding |

**Where rounding decides.** Some fields are legitimately far off in a few cells: a species used up exactly or not quite (`milbrandt2_cold`: a drop number of 1382 against 0),
gates of `sample_sweep` on steep gradients, residuals near zero (`noah_column`'s `reslin_a` 1.6 x its peak, `noahres_a` 8e-4). There is no list of exceptions and no
looser tolerance for them. A field over the tolerances is run on the processor 16 more times with every float input moved by one unit in the last place or not at all;
cells the processor itself moves by a quarter of the error or more are left out, and the rest is judged by the same tolerances. Thresholds are met by chance, so as many
as half that number of cells more may be off (seen: 3 beside 11). With no such cells there is no allowance. The table shows their number ("rounding decides").

Two known harmless differences are written into the comparison: subnormal numbers count as zero (Apple GPUs flush them), and a level under 1e-20 of its field's
largest value is compared with that, not with its own (`ysu_column`'s dqc: 4e-31 of the peak, zero on the GPU).

**Stores that change nothing.** A missing store does not show where the value was there already. Fields the kernel may write that did not change get a second launch
with those fields moved by 1/64; a kernel that did nothing at all gets one with inputs far from the storm's. What still does not change is listed: nothing is known of it.

**Arrays reached by address.** RUC's soil code gets a table of 847 addresses (`ptrs`) instead of arguments. The check compares the memory behind each, with the name and type
the source gives it (`#define a7 ((bool*)ptrs[7])`); memory without one is read as floats. Zero words there are not nudged as tiny floats: they could be flags. Rounding is looked for in up to
`NUDGES * ROUNDS` launches, as long as cells remain.

**The result** is `runtime/cache/metal/check-KEY.json`; the key: macOS build, GPU, the translator, shims, runtime and comparison (hash), ArWen's version, numerics settings.
Another key means the check is due; until it has run, the last key's list of wrong kernels goes on. A wrong kernel runs on the processor from then on, with a warning in the
log at each start. A kernel launched on the GPU that was never checked is logged once and listed in `kernels.report()`. By name: another grid size makes other
texts of some kernels (`calc_p_alpha`), and those are not checked again.

**Not covered.** `beam_block` (radar over terrain), `relax_target3d` (fronts, sounding pockets; compared as whole storms, below), the physics suites unless named (`--suite ID` adds a storm with one),
`wrf_smag_surface_scalars` (does nothing in these runs), the radar's, maps' and cloud's single kernels (tests/test_metal_radar.py compares them with the array operations they stand for), `ops.py`'s plain operations (tests/test_metal.py compares them with
NumPy). A store whose change is under the field's own rounding cannot be seen to be missing. The compare is with the processor's binary32 build, not with binary64.

**The other microphysics** (Dec 30, a 25 min storm each, 48 km on 2 km, kernels compared as above). No kernel wrong: Kessler, Lin, WSM3, WSM5, Ferrier, WSM6, WDM6, WSM7, WSM6R, Milbrandt-Yau,
Morrison, NSSL, Thompson aerosol-aware. Thompson (8): one field over the limit, `thompson_warm_frozen_source_network`
`graupel_number_per_kg`, 2.2e-2 of its level, in cells where the last graupel melts. It is rounding: in all three cells that differ, a tiny nudge of the inputs moves the processor's own answer by as much. For
WSM7 (pointers of two kinds in one expression) the processor runs the scheme's main kernel. NSSL runs on the GPU since `shim.metal` has a `tgammaf`, which Metal lacks: within 0.95 units of the last place of the exact value (every 32-bit
input of ordinary size, on the processor; a sample on the GPU). A step on 64 km at 2 km went from 0.147 to 0.045 s, with all 92 kernels compared right. Schemes that cannot start on a Mac: `environment.MP_NOT_ON_MAC`.
Since then, over the same hour: Thompson with 2-moment graupel/hail (38; its tables made here, `maketables --hail`; 110 kernels right) follows the processor's storm too.

**P3 (50-53) and Jensen-ISHMAEL (55)** run on the GPU since the translator takes forward jumps (`cu2msl.jumps`: a flag, and a break out of each loop on the way), arrays and tables of pointers, and shared memory
handed over by reference. Two things of theirs to know:
- `1 - exp(-x)` with `x` next to 0 wants every digit of `exp`, and Metal's own is a digit off. P3 evaporated its last rain many times too fast by that. Behind a `1 -` the translator puts `cc_exp_near0`, rightly rounded but for 1 in 500.
- `p3k_levels_process` was wrong until Dec 31: `1 / lamc^6` in the freezing of cloud droplets is subnormal for the smallest droplets, which an Apple GPU takes as 0, so none froze in very cold cloud.
  `translate.SMALL` puts the same factors in another order for the GPU's text. The check had flagged it, and it was put down to made-up inputs here: it was in the grown storm's own cells.
- The check still calls `ishk_levels` wrong, which is not in its own storms (9, 10, 28).
  For ISHMAEL the first steps agree, and in the grown storm at most 21 of 51,200 cells of a field differ,
  mostly ice shapes at a cut-off (in three cells the GPU drops the last ice and the processor keeps it); a nudge explains only some of them. What decides is an hour of storm, on both, beside one from a nudged start. Correlation at 60 min, GPU against processor (nudged against processor):
  P3 (50) 0.986-0.997 (0.939-0.993), P3 (52) 0.975-0.992 (0.959-0.992), ISHMAEL 0.972-0.999 (0.92-0.98). The grid follows the storm in jumps of 16 cells, and a nudge can move a jump by a few minutes: line the maps up before comparing.

Then an hour of the same storm (64 km, 2 km) with each of the 14 on the GPU, on the processor, and on the processor from a start nudged by a millionth. The maps at 60 min, GPU against processor: rms difference at most 0.6 to 6 % of a
field's spread for Milbrandt-Yau, Morrison, NSSL, Thompson, WDM6 and WSM7 (the nudge: 0.6 to 5 %), under 0.6 % for the others; strongest updrafts within 0.3 m/s; nothing but finite numbers.

**Starting conditions** (Dec 30, 20 min each on the GPU and on the processor, 120 km on 2 km): every kind of front, crossing fronts, three at a low, a sounding pocket, a wind brush, an initiation zone, auto outbreak, the four ways to start a storm,
an ellipse, a moving and a growing domain, large-scale lift, the southern hemisphere, a hurricane, lake snow, the simulated weather, and terrain (Rockies, Appalachians, ridge, hill, with a front and a pocket, with a nest, growing). All finite, nothing
running away, and the same storm on both. Over terrain ArWen sets up its base state through its own library, which has no Mac build: `cpu/runtime/host_entries.cpp` has those entries too (2 to 3 ms a start).

**Checking a new kernel live** (`ARHTMODELVIEWER_METAL_CHECK_NEW=1`, off): the first launch of a kernel never checked runs on both, and a wrong one moves to the processor at
once. Measured on a 64 km, 1 km storm with 73 such kernels, 2 processor threads: 3 s more in all, 32 s when the processor's builds had to be compiled first; later steps cost
the same. Its limits: one launch, at the start of the storm, when most microphysics has nothing to do; and it rewrites the kernel's arrays, so another
thread must not be reading them.

**That it finds faults** (before `noah_column` was kept on the processor): `noah_column` with `CC_NOINLINE=none` fails in `sh2o_a` alone; with `ref` it passes, as do the other recorded launches of the Noah, YSU and MYNN
suites. Eight real kernels made wrong with `--fault` (one small field 1 % off, or a store left out) were all found, no other was blamed, and the next process ran them
on the processor. `tests/test_metal_check.py` does the same with small kernels.

## Noah's soil water: a fault of Apple's compiler
`noah_column` gave a liquid soil water (`sh2o_a`) of 0 in layers 2 to 4 on the GPU, with every small helper inlined (`CC_NOINLINE=none`). The fault is Apple's compiler's,
not the translation's (macOS 26.5.2, 25F84, M5 Pro):
- Taking out the call for glacier columns, which that launch never reaches, makes the answer right. So does keeping `powf` out of line. Neither changes what the text means.
- With every local variable given a first value it is still wrong.
- The kernel cut down to 190 lines without ArWen's arrays gives 0.5 0.5 0.5 3 on the processor, with nothing from the address and undefined-behaviour sanitizers, and 0.5 0 0 3 on the
  GPU. Again, removing a block whose results nobody reads cures it.
- It needs the precise math functions: fast ones are right in safe and relaxed mode. Optimising for size does not help.

Which pass does it is not known; it goes away with small changes to the text, so there is nothing to translate differently. `CC_NOINLINE=ref`, once the default, keeps helpers that write through
a reference or a pointer out of line and gives the right answer in the recorded launch, but only by avoiding the text that fails. So the processor runs `noah_column` and its urban, FASDAS and irrigation
forms, which share its body. Other kernels can meet the same fault: that is what the check is for.

## The speeds in the Physics tab
`tests/mac_speeds.py` writes `speeds.json`: how many times real time each scheme and suite ran one small storm, and the kernels the processor ran for it. Run it again after a new ArWen
or a change here, with nothing else running (about 20 minutes). `environment.mac_speeds` turns the kernels into the page's words; a test fails if a choice has no speed or a kernel no words.
The page shows them only when the model runs on a Mac's GPU. No other option of the setup page (nests, zooms, terrain, fire, snow, hurricane and Weather mode, radars) moves a kernel to the
processor, but for the radar's `arht_clear_air`, a small step every run with a radar has.

## Numerics
`translate.NUMERICS` sets `GPUWM_BINARY32=all` in `activate()`, before gpuwm compiles anything; a value the user set stays. `translate.source_for` applies ArWen's
rewrite on every route, RawModule included (the CPU backend skips it there). Metal has no binary64. With `1`
(ArWen's measured list) the advection, turbulence and some microphysics units keep binary64 words and would run in software binary64. ArWen itself has
not measured all units under `all`. Not used: `GPUWM_FAST_DEFAULTS`.

## Selecting it
`backend.py`: `metal` only when asked for; `auto` takes the processor on a Mac. A `metal` that cannot run raises and does not fall back. `cp.__cpu_backend__` stays true
and `backend.plain_paths()` says so for the viewer's own code. A speedup below runs on Metal only where it asks for it.

## Where the gated speedups opt in
These ask for "not the CPU stand-in" (`__cpu_backend__` / `is_cpu()`) or `on_nvidia()`. Only what is marked **on** runs on Metal.

| place | what it gates | on Metal |
|---|---|---|
| `nest.py` `_interp` (FAST_INTERP) | one kernel for float32 interpolation | **on** |
| `nestedges.usable` | edge strips stay on the GPU | **on**; the tendency is divided in binary32 (last digit) |
| `engine.py` FAST_DRIFT, LATE_CHECKS | drift correction in three launches; health checks read a step later | off: right on Metal, but no gain |
| `radar.py` FAST_VROT, FAST_SAMPLE, FAST_CONTAM, FAST_NOISE; `products.py` swaths | radar and map products in single kernels | **on** |
| `volume.py` `_outlines`, `chase_snapshot`; `filters._on_gpu` | cloud outline, detached copies, line filter | **on** |
| `volume.py` `_metal` (`metal_interp.py`) | the 3-D cloud's resampling as GPU kernels, SciPy's binary32 result from pairs of binary32 numbers | **on** (Metal only) |
| `arwencache.fresh` (`on_nvidia`) | answers kept between steps, no GPU code | tried: no change without a physics suite (1.70 s a zoom step either way) |
| `engine.py` free-memory budget | reads the pool's used bytes | `used_bytes()` is real here |
| `sim.py` `_suite` | suites refused | **on**: all but TEMPO's |
| `server.py`, start resolution for a slow machine | 3 km default | a choice for the owner, after timing the app |

ArWen's CUDA graphs and joined launches stay off (the stand-in refuses capture; one queue with batches does the same job).

## A tornado zoom's step
Measured on an M5 Pro: a 64 km storm with a 5 km zoom down to 56 m, 6 s of model time a step. 3.68 s a step at first, 1.08 s now (GPU busy 2.22 -> 0.90 s, waits
837 -> 60, ~30,000 launches). What it took, largest first:
- **By-value tables read in place.** `rk_copy_words`, `rk_zero_words` and `glue_add_arrays` get a 1.5 KB table of addresses by value; the translation copied it into
  every thread, a third of the GPU's time. A `const` struct is a `constant&` now.
- **Waits**: the reductions, products, joins and rolls above, `FAST_INTERP`, the edge strips.
- **Whole numbers** (`cu2msl.cheaper`): 32-bit index products, no division to wrap an index that is inside, none to rebuild a thread's position. Results bit for bit the same.
- **Switches** (above): a third of the GPU's time. The turbulence kernels ask about boundaries and moisture at every point they read; `wrf_smag_flux_s` takes a third of what it did.
- **Division** (`cu2msl.divisions`, `cc_quotient` in `shim.metal`): from the reciprocal and one correction, each with fused multiply-add. The same bits as Apple's precise division
  in 5 billion random pairs, zero, infinity, NaN and tiny numerators included (a denominator over 8e37 gives 0), for a fraction of its cost.
- **`size_t` is `int`** (`cu2msl.narrow`): 64-bit index arithmetic is slow. A text whose structs need the type keeps it.
- **Launching**: `Pipeline.quick` packs plain arguments with one precompiled `struct`.

The last three and the skipped filter change no bit of the zoomed storm.

Tried, without gain: other thread group shapes (under 2 %); the grid's sizes in the text as well; ArWen's fused routes (5 %, and other numerics). Division without the
correction of the reciprocal is right in all but one quotient in a few hundred million, and that one is enough to change the storm.

Tried and taken out: a concurrent encoder with barriers only between launches that share a block. Two launches in three need one; 1 % faster.

Against the processor the zoomed storm differs mostly by what a nudge of 1e-6 in the starting temperature does (at worst 3x that, rain in the finest nest after 5 steps).
