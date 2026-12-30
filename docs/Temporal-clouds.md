# SUSWRF 3.4.8 | Temporal clouds

> 3.4.10 changed the clouds again. See [Cloud rendering in 3.4.10](Clouds-3.4.10.md); where the two differ, that one is right.

December 21, 2026 · Chase mode, WebGL2

This document describes the code in `web/js/chase/cloudtemporal.js`, `cloudmotion.js`, the temporal parts of `render.js` and the settings in `game.js`, `priority.js` and `chase.html`. Behaviour and figures in this document come from the code and from the node tests. GPU timings are only in the Measured results section.

## 3.4.9 changes

- The low-res march now receives the power flashes (their upload was skipped for a program with no `pwN`), and they count as reactive.
- A ray that ends on the ground or on an object is marched through the centre of the full-res pixel it passes through; only rays into the open sky keep the sub-pixel jitter. The resolve weights those samples from the same centre. This replaces "Sub-pixel jitter" and "Ray stop" below for such rays.
- Far ground with neither usable samples nor history is estimated from the rays that go farther.
- The flash response is scaled by the night exposure. `dynscale` resets only happen while Dynamic resolution is on.
- `tests/temporal_visual.py` compares scenes; `tests/temporal_sessions.py` runs replay, multiplayer, resource and endurance sessions. Results and remaining defects are in the changelog.

## What it does for the player

The volumetric clouds are the most expensive part of a Chase frame. With Temporal clouds on, the clouds are marched at a lower internal resolution. Each frame samples a slightly different sub-pixel position. A resolve pass combines the current samples with the previous frames' result and rebuilds the clouds at full resolution. The history follows the camera and the cloud's own wind-driven motion.

The ground, roads, cars, trees, buildings, debris, rain, snow, hail, lightning channels, power flashes, stars, bloom and the HUD are still drawn at full resolution every frame. They never enter the history. Contrast and tone mapping follow the resolve.

Off uses the updated native march without reconstruction. Both paths share the revised density, sampling and lighting code. See [Chase visual revisions](Chase-visuals.md). The original implementation and its measurements are documented below for reference.

## Settings

The Quality card of the settings has two rows. The HUD card has two developer rows. They are saved with the other display settings. They are not part of the Quality presets, so existing profiles do not change to Custom.

### Temporal clouds

| Option | Internal cloud scale (per axis) | Notes |
|---|---:|---|
| Off (native clouds) | 1 | Native cloud pass. No history, no extra memory. |
| Performance | 0.5 | Fastest. |
| Balanced | 0.67 | |
| Quality | 0.75 | |
| Ultra Quality | 0.85 | |
| Automatic (recommended, the default) | 0.5 to 0.85 | Chooses the scale from GPU time and simulation load. |

The scale applies to the internal picture size. That size already includes the render scale and dynamic resolution. At 1280 × 720 internal, Balanced marches 858 × 482 cloud samples.

History parameters per mode (`PRESETS` in cloudtemporal.js):

| Mode | alphaMin | clipGamma | clipReact | reactiveMax | reactiveGain | motionGain | maxAge | Jitter phases | sigma |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Performance | 0.07 | 1.00 | 0.55 | 0.30 | 0.60 | 0.25 | 15 | 16 | 0.55 |
| Balanced | 0.08 | 1.10 | 0.55 | 0.35 | 0.65 | 0.25 | 15 | 16 | 0.52 |
| Quality | 0.09 | 1.20 | 0.60 | 0.35 | 0.70 | 0.20 | 15 | 8 | 0.50 |
| Ultra Quality | 0.10 | 1.25 | 0.60 | 0.40 | 0.75 | 0.20 | 15 | 8 | 0.48 |
| Automatic | uses the fixed preset whose scale is nearest to its current scale | | | | | | | | |

- alphaMin: the steady-state weight of the current frame.
- clipGamma: the half-width of the variance-clip box, in standard deviations.
- clipReact: the clip factor at reactive 1. The clip tightens in reactive areas.
- reactiveMax, reactiveGain: reactive moves the current-frame weight toward reactiveMax by min(1, gain × r). Reactive alone never raises it above reactiveMax.
- motionGain: extra current-frame weight at large screen motion (2 to 64 px per frame).
- maxAge: frames counted for accumulation (15 in every mode: the age shares a half-float channel with the horizon class, so it is capped below 16).
- Jitter phases: length of the Halton(2,3) sub-pixel cycle.
- sigma: Gaussian width of the sample weight, in low-res pixels.

### Automatic

Automatic uses the ladder 0.5, 0.6, 0.67, 0.75, 0.85.

- It starts at 0.67, or lower if the load cap is lower.
- It keeps an average of the whole-frame GPU time.
- It steps down one level after 0.5 s above 1.08 × the frame budget, or two levels above 2.2 ×.
- It steps up one level after 2.5 s below 0.72 × the frame budget. If that step does not last 8 s, the next wait is twice as long, up to 5 minutes.
- It changes at most once every 2 s. It ignores 400 ms of measurements after a change.
- The load level caps it: level 0 at 0.85, level 1 at 0.75, level 2 at 0.67, level 3 at 0.6, level 4 at 0.5. Simulation Priority starts at level 2.
- Without a GPU timer it goes by the time between frames. That shows when the GPU is too slow, not how much is left, so a step up is only tried now and then.

The cloud scale is the first knob. While the cloud scale is above 0.5, dynamic resolution does not step down, unless the frame is above 2.2 × its budget. While dynamic resolution is below 1 and the frame is within budget, Automatic receives a neutral GPU time, so it does not raise the cloud scale before dynamic resolution recovers. A scale change resets the history.

### Cloud resolution

Match mode, 100 %, 85 %, 75 %, 67 %, 60 % or 50 %. Match mode uses the scale of the selected mode. A number overrides the mode's scale, also in Automatic. Values are snapped to 0.5, 0.6, 0.67, 0.75, 0.85 and 1. The row is disabled when Temporal clouds is Off.

With a local simulation priority, `ChasePriority.cloudCap(level)` caps the cloud resolution:

| Priority level | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Cloud resolution cap | 1 | 0.85 | 0.67 | 0.6 | 0.5 |

Graphics Priority, joined clients, test drives and replays have no local budget and no cap. The cap multiplies with the render scale of the same level.

### Cloud diagnostics

A checkbox. When on, the HUD shows these lines at the top right:

- the mode and the active debug view;
- the cloud size, its share and the output size;
- cloud march and resolve GPU time, and the whole-frame GPU time;
- history acceptance in %, the current-frame weight (alphaMin), and the extra video memory;
- the reset count and the last reasons, plus the camera-cut count and its last reasons.

When the path is not running, one line shows "Temporal: off", the setting and the reason.

Diagnostics also turn on the split GPU timing and the acceptance readback:

- On every 4th frame, two consecutive TIME_ELAPSED queries replace the whole-frame query. One covers the low-res march. The other covers the resolve. Results are read without waiting and kept as a moving average.
- Every 250 ms, the history is reduced to a 16 × 16 target and read back through a pixel buffer and a fence. The read never blocks. "Accepted" counts pixels whose history age is at least 2.

### Cloud debug view

Shows a temporal buffer instead of the picture. It needs Temporal clouds on and is reset to Off on every reload.

| View | What it shows |
|---|---|
| Cloud depth | Log-scaled representative cloud distance. Blue: at infinity. |
| Motion vectors | Red and green: screen velocity. Blue: its size. Magenta: reprojected off screen. |
| Valid history | Green where history was kept. |
| Rejected history | The rejection reason: blue reset, yellow off screen, magenta disocclusion, orange depth, red transmittance, cyan no consistent current sample (history kept). |
| Confidence | Red: reactive. Green: history age. Blue: confidence × age. |
| Current frame only | This frame's reconstruction before any history. |
| Reconstructed | The resolved cloud before compositing. |

## Pipeline

Every step below runs only when Temporal clouds is on and supported. Both paths share steps 1 and 2.

1. The geometry pass draws the G-buffer at full internal size: albedo, distance (`gb.dist`) and emissive light.
2. Volume mixing, the dust simulation and the far tiers use the updated snapshot clocks.
3. Low-res cloud march (`cloudLoSource`, program `tc.lo`).
4. Resolve (`ctx.resolve` in cloudtemporal.js) at full internal size.
5. Full-res surface and composite (`surfaceSource`, program `tc.surf`).
6. Stars, ground dust, precipitation, lightning channels, power glows and bloom, unchanged.

### Low-res cloud march

The program is built from the 3.4.7 cloud shader by string hooks. If any hook is not found exactly once, the temporal path stays off.

- Size: lw × lh = internal size × cloud scale, rounded.
- Sub-pixel jitter: Halton(2,3) from index 1, in low-res pixels, in [-0.5, 0.5). It is added to P[8] and P[9] of the cloud projection only. Low-res texel i then shows the ray through unjittered screen uv (i + 0.5 + jitter) / lw.
- March start: a stratified per-pixel phase plus a golden-ratio sequence per frame, wrapped to [0, 1). This moves the start of the near and far cloud march each frame. The coarse terrain search keeps the fixed 3.4.7 hash, so its stop agrees with the full-res surface pass.
- Ray stop: the same ground plane, coarse terrain search and geometry stop as 3.4.7. The geometry distance is read from full-res `gb.dist` with `texelFetch` at the full-res pixel that the jittered ray passes through. Negative prelit map distances count as in 3.4.7.
- Removed: the sky, the ground and geometry shading, the cloud contrast, ACES, gamma and the night alpha. The map samplers are not referenced.
- Output 0 (RGBA16F): `vec4(col, T)`. Linear HDR in-scatter, premultiplied, with the far cloud included (`col += T × fc; T *= Tf`). This is the value that fed `c = col + T × bg` in 3.4.7, before the contrast step.
- Output 1 (RGBA16F): `vec4(tRep, tFront, reactive, tStop)` in box units along the normalised ray.
  - tRep: the contribution-weighted depth, Σ(T·α·t) / Σ(T·α) over the near and far march. If the sum is below 1e-4, tStop.
  - tFront: the first t where T drops below 0.9. Else the far march's equivalent, else tStop.
  - reactive: the near march's weighted mean of max(fine-nest term, 2 × dust share, flash share). The fine-nest term is 0.3 × (1 − smoothstep(0.10, 0.18, cell km)), so it is at most 0.3.
  - tStop: the ground, terrain or geometry distance, or 1e4 for sky.

### Resolve

One full-screen pass at full internal size. It reads the two low-res outputs, `gb.dist`, and the previous history colour and aux. It writes the new history colour `vec4(col, T)` and aux `vec4(tRep, age, reactive, foreground distance)`. The two history sets are swapped each frame.

**TAAU gather.** For each full-res pixel the 3 × 3 low-res samples around it are read.

- Each sample is weighted by exp(−d² / 2σ²), with d the distance from the pixel to the sample's jittered position.
- Each sample is classed by its own ray pixel's `gb.dist`: SKY if tStop ≥ 5000 (the sentinel), GEOMETRY if tStop matches that pixel's distance within 2 % + 5 m, TERRAIN otherwise.

**Depth-consistent upsample.**

- Pixel with a surface in `gb.dist`: weight exp(−(|tStop − pd| / max(12 % pd, 5 m))²).
- Pixel without a surface (sky or coarse terrain): GEOMETRY samples get weight 0. A jitter-weighted vote between SKY and TERRAIN samples decides the class. Only samples of the winning class count. TERRAIN samples are also weighted by log-depth agreement with the strongest terrain sample. Sky and terrain samples are never averaged together.
- tRep is averaged in inverse depth, so the sky sentinel cannot dominate it.
- No consistent sample (weight sum ≤ 1e-4): valid history is kept unchanged. Without history, the best-matching sample is used. A surface nearer than that sample's tStop and tFront, such as a wire against the sky, gets no cloud in front (`(0, 0, 0, 1)`).

This keeps cloud from bleeding over car, tree and pole edges and keeps foreground shapes out of the sky.

**Reprojection.**

- Surface pixel whose cloud medium lies near the surface (tRep ≥ 0.5 × pd): the surface point `eye + rd × pd` is reprojected.
- tRep above 40 box units: treated as infinitely far. The direction is reprojected.
- Otherwise: P = eye + rd × tRep and Pprev = P − cmMotion(P). The displacement is used only if every component is below 1 box unit.
- uvPrev = prevVP × Pprev. prevVP is last frame's unjittered view-projection in box units. Camera motion comes only from prevVP.
- History colour uses a 5-tap Catmull-Rom fetch, renormalised, with a bilinear fallback for non-finite results. History aux uses a nearest fetch.

**Wind-aware motion without double counting (cloudmotion.js).** The volume's coarse content moves only on frames where a mix pass ran. The box mixes at most every 125 ms, the nests at most every 50 ms. The sub-grid detail moves every frame with the storm drift. The motion is therefore:

- box: D = kPerM × (drift × dTShown + (W_box − drift) × dTMain)
- nest i: D_i = kPerM × (drift × det_i × dTShown + (W_i − drift × det_i) × dTIns)
- det_i = smoothstep(0.12, 0.35, nest cell km). It is 0 on the tornado's fine nests, which draw no sub-grid detail.

The parts of the formula:

- dTShown is the change of the displayed model time since the last frame. It is signed.
- dTMain and dTIns are the model time the box and nest content actually advanced. They are non-zero only on frames where that pass ran, with a warped blend, and not on a volume arrival.
- W is decoded from the newest wind texture: (byte − 128) × 0.5 m/s, half resolution, cell-centred.
- Nests blend coarsest to finest with the renderer's own 20 % border weight. Content beyond the box (the far cloud) gets zero motion.
- Without wind, or without a warped blend, only the detail drift remains.
- Tornado positions are already glided to the displayed time in game.js. They are used only for the reactive mask, never as motion.

**History rejection.** History is rejected when any of these holds:

1. Reset: the plan asks for one, or no history exists yet, or the targets are new.
2. Off screen: uvPrev outside [0, 1], or behind the previous camera.
3. Disocclusion: non-finite aux; geometry now but sky before; sky now but geometry before; surface distance mismatch above max(8 % of the expected distance from the previous eye, 10 m) on the surface-point path, or above 30 % of the pixel distance + 10 m on the cloud-point path.
4. Depth: only where opacity exceeds 0.05 in both frames. The history tRep is compared with the distance from the previous eye to Pprev. Confidence is 1 − smoothstep(0.25, 0.6, relative error). Where layers overlap (tFront < 0.7 × tRep) the band is 0.5 to 1.2. A point at infinity matched with a finite one gives 0.
5. Transmittance: |ΔT| > 0.6 and the history lies more than twice the clip box away.

**Variance clipping.** Colour is compressed with c / (1 + L) and converted to YCoCg. T is a fourth channel. Mean and standard deviation come from the depth-weighted 3 × 3 neighbourhood. The box is mean ± γσ with γ = clipGamma × mix(1, clipReact, r). It is widened to include the current value. History is clipped along the line toward the box centre, not per channel.

**Blend weight** (weight of the current frame):

1. age = min(history age + 1, maxAge), or 1 when rejected.
2. a = max(alphaMin, 1 / age).
3. Reactive: if a < reactiveMax, a moves toward reactiveMax by min(1, reactiveGain × r).
4. Motion: a += (1 − a) × motionGain × smoothstep(2, 64 px, |velocity|).
5. Sample coverage: a ×= mix(0.6, 1, strongest sample weight).
6. Clamp to at least 0.5 × alphaMin. Then a = 1 − (1 − a) × confidence.
7. a = 1 on rejection. a = 0 when no current sample is consistent and history is valid.

**Reactive masks.** r is the largest of the march's reactive value, cmReactive at P and at Pprev, and the frame's global reactive value:

- Vortex core: 0.6 × s out to 1.5 core radii, falling to 0 at 4 core radii. s runs from 0.8 (weak) to 1 (60 m/s and above). The core radius is clamp(40 + 3 × wind, 80, 450) m. Faded above 4 to 8 km height.
- Mesocyclone halo: 0.2 out to Rm, falling to 0 at 2 Rm, with Rm = clamp(8 × core radius, 1.2, 3) km.
- Changed nest box: 0.6, then 0.45, 0.3 and 0.15 over the next frames. Applied in both the old and the new box with soft edges.
- Shear and rotation in the finest nest (cell below 400 m): up to 0.5, from |vorticity| + deformation / 2 between 0.02 and 0.1 s⁻¹.

**Tornado protection.** Up to 4 current vortices and up to 4 previous positions are masked, so no ghost funnel stays at the old position. Inside the mask history is kept, not dropped. It is moved with the nest wind and held close to the current frame by the tighter clip. reactiveMax caps how far the mask raises the current-frame weight.

### Full-res surface and composite

The surface program is the 3.4.7 cloud shader with the cloud and far-cloud march replaced by a read of the resolved `vec4(col, T)`. Everything else is 3.4.7:

- sky and physical sky;
- coarse terrain search;
- ground and geometry lighting, including the cloud shadow, headlights, lamps, power-flash light and the storm-tinted map light;
- haze;
- cloud contrast, `c = col + T × bg`, sun-disk suppression, ACES with exposure, gamma, and the night alpha from T.

It writes where the 3.4.7 cloud pass writes: the bloom target or the canvas. On this path the old `view.blend` frame blending is off and the bloom output's sky-noise filter is skipped.

### What stays out of history

Only the cloud in-scatter and transmittance (`col`, `T`) are accumulated. The far cloud, dust and precipitation inside the volume are part of that value.

Everything else is drawn fresh at full resolution each frame and never accumulated:

- sky, sun disk, terrain and all G-buffer geometry;
- lighting of the ground and geometry, and haze;
- stars, ground dust puffs, rain, snow and hail streaks;
- lightning channels, power-flash glows, bloom and the HUD.

Contrast, exposure and tone mapping are applied after the history, so changing them needs no reset.

## History resets and reactive events

A reset discards the history for one frame. That frame is the current reconstruction alone.

| Source | Reasons |
|---|---|
| Policy (`CloudTemporal.step`) | `init`; `enable` (turned back on); `mode`; `resize`; `scale` (cloud scale changed, including Automatic steps); `stall` (more than 1 s since the last temporal frame); `recentre` (volume box changed); `volume` (volume replaced without a blend); `camcut:<reason>`; `context`; `gfx`; `eye-jump` (eye moved more than 200 m in a frame); `rotate` (view turned more than 25° in a frame) |
| render.js | `resume` (a 3.4.7 frame in between); `gap` (more than max(500 ms, 4 × the average frame interval)); `fov` (more than 10 % in one frame); `dynscale`; `recentre` on a scale change of the box; `settings` (quality, nest step, detail, relief, density, rain, storm tint, bounce, tornado dust, far cloud, dust haze); `context` (WebGL context lost); `Render.resetTemporal(reason)` |
| Resolve | no history yet, or new targets after a size change or a release |

The policy also has an 8 % field-of-view rule. render.js does not pass the field of view to it, so only the 10 % rule above applies.

game.js reports camera cuts through `view.camCut`:

- respawn, ground in, start, ride along, on foot, into car;
- view switch (including hood and driver views), free camera, watch chaser, spectator view, fly to, spectate, start driving;
- teleport, ground jump, zoom jump, field-of-view jump above 15 %;
- frame gap above 500 ms, tab visible again, context lost;
- new run, test drive;
- replay seek, replay jump, and the first volume requested after a seek ('replay volume');
- photo;
- settings changes: temporal, cloud scale, debug view, gfx, resolution, scale, dynamic resolution, tricubic, blend, far, nest step, preset and reset.

Reactive events lower the history weight without discarding it. The frame value is held and halved every frame.

| Event | Value |
|---|---|
| Lightning or power flash | min(1, 4 × flash light change + 0.5 when the power-flash count changes + 0.25 while a flash is lit) |
| Light volume rebuilt | 0.35 |
| Volume crossfade without wind warp | 0.5 × (1 − blend fraction) |
| Volume arrival | 0.1 |
| Nest moved, added or removed | 0.15 × the nest-change strength, plus the regional mask above |

## Fallback behaviour

The temporal path is not used when any of these holds:

- cloudtemporal.js is not loaded;
- fewer than 16 fragment texture units;
- a shader hook is missing;
- `CloudTemporal.create` fails: no WebGL2, no EXT_color_buffer_float, fewer than 3 draw buffers, a compile or link error, or an incomplete framebuffer;
- the low-res or surface program fails to compile.

In those cases Chase draws the 3.4.7 pass. The stats report `active: false, fallback: true` and the reason.

Compiling. Nothing temporal is compiled while the setting is Off. When the saved setting is a temporal mode, `Render.init(canvas, { temporal })` compiles the programs during the loading screen and draws each once into its real target formats (a warm-up), because ANGLE on Direct3D 11 finishes the real shader compile at the first draw. When the setting is switched on during a session, the programs compile in the background with KHR_parallel_shader_compile (the 3.4.7 pass draws meanwhile, stats reason `compiling`), then two frames report `preparing`, then the warm-up runs: a one-time pause. The browser's GPU shader cache keeps the result, so later page loads are fast.

Other cases:

- **CloudMotion missing or its GLSL rejected:** the resolve uses a zero-motion stub. Camera reprojection still works. The error is in `motionError`.
- **Error during a frame:** any open timer query is ended and the default framebuffer is bound. The temporal context is disposed and its memory freed. The 3.4.7 pass draws that frame and every later frame until the page is reloaded.
- **Off for 120 frames:** the temporal targets are released. They are recreated when the setting is turned back on.
- **Photos:** always use the 3.4.7 pass. The next screen frame starts a fresh history.
- **WebGL context loss:** behaves as in 3.4.7. The page must be reloaded, and the HUD says so.
- **tests/chase_gpu.html:** sends no temporal fields, so it draws the 3.4.7 picture.

## Video memory

`vramBytes` in cloudtemporal.js counts:

- low-res outputs: 2 × RGBA16F at lw × lh, 16 bytes per low-res pixel;
- history: 2 ping-pong sets × (RGBA16F colour + RGBA16F aux) at W × H, 32 bytes per internal pixel;
- debug target: RGBA8 at W × H, only while a debug view is on;
- about 2 KB for the stats target, the pixel buffer and two dummy textures.

W × H is the internal size, after the render scale and dynamic resolution. The 3.4.7 targets are unchanged and not counted. Driver padding is not included. The table assumes internal size = output size.

| Internal size | Performance (0.5) | Balanced (0.67) | Quality (0.75) | Ultra Quality (0.85) | 100 % override | Debug view adds |
|---|---:|---:|---:|---:|---:|---:|
| 1280 × 720 | 31.6 MiB | 34.4 MiB | 36.0 MiB | 38.3 MiB | 42.2 MiB | 3.5 MiB |
| 1920 × 1080 | 71.2 MiB | 77.5 MiB | 81.1 MiB | 86.1 MiB | 94.9 MiB | 7.9 MiB |
| 2560 × 1440 | 126.6 MiB | 137.8 MiB | 144.1 MiB | 153.1 MiB | 168.8 MiB | 14.1 MiB |
| 3840 × 2160 | 284.8 MiB | 309.9 MiB | 324.3 MiB | 344.6 MiB | 379.7 MiB | 31.6 MiB |

Automatic lies between the Performance and Ultra Quality columns. History is 28.1, 63.3, 112.5 and 253.1 MiB of these totals. The rest is the low-res outputs. The HUD figure comes from the same function. The memory is shared with the CuPy model on the same GPU.

## Texture units

| Program | Samplers used | Units |
|---|---:|---|
| 3.4.7 cloud pass (Off) | 16 | 0–15, unchanged |
| Low-res march | 12 | 0 vol, 1 farT0, 2 gnd, 4 noise, 5 light, 7 gb.dist (full res), 9–12 nests, 14 dust, 15 farT1 |
| Surface and composite | 15 | 0 vol, 1 resolved cloud or debug, 2 gnd, 3 map, 4 noise, 5 light, 6 G-buffer albedo, 7 gb.dist, 8 detail map, 9–12 nests, 13 G-buffer light, 14 dust |
| Resolve | 10 | 0 current col/T, 1 current depths, 2 gb.dist, 3 history colour, 4 history aux, 6 box wind, 7–10 nest winds; 5 and 11–13 free |
| Resolve with motion stub | 5 | 0–4 |
| Acceptance stats | 2 | 0 aux, 1 colour |

The low-res program still declares the 4 unused map and G-buffer samplers (16 declared). The temporal path is refused below 16 units.

## Known limitations

- **Horizon at low-res precision.** `gb.dist` does not contain the coarse terrain. For a pixel without a G-buffer surface, the sky/terrain decision is a vote among low-res samples. The terrain horizon is therefore decided at low-res precision per frame and softened over frames to an edge about one low-res texel wide. A sky gap narrower than about one low-res texel, with only geometry samples around it, keeps its history or takes a geometry-stopped sample for one frame.
- **Terrain search runs in both passes.** The coarse terrain heightfield search runs in the low-res march and again in the full-res surface pass. The surface pass also keeps the physical sky. The saving comes from the cloud and far-cloud march only. Baseline profiling showed that cloud cost does not fall in proportion to the pixel count.
- **GPU timer noise.**
  - Headless Edge offers only TIME_ELAPSED queries, no timestamps.
  - On D3D11 these include other GPU work, such as CUDA kernels, that ran in between.
  - Split timing runs on every 4th frame and only with diagnostics on.
  - Automatic uses whole-frame time.
  - Disjoint periods are dropped.
- **Below 1 fps.** The policy resets the history after any gap of more than 1 s, and render.js resets after a gap of more than 4 × the average frame interval (at least 500 ms). Below 1 fps every frame is therefore a reset: the low-res current frame with no accumulation.
- **Not benchmarked:**
  - night, lightning, rain, hail and debris (the GPU harness has no rain or lightning);
  - accelerated replay, nest relocation, multiplayer driving and populated terrain (no harness paths);
  - long sessions and memory growth.
- **One representative depth per pixel.** Overlapping cloud layers that move differently rely on the clip and the depth test.
- **Newest wind only.** During a volume blend the exact motion uses a mix of old and new wind. Only the new wind is sampled.
- **Untuned values.** The depth tolerances (12 %, 5 m, 8 %, 30 %) and reactive strengths are starting values.
- **Jitter period.** 16 frames (Performance, Balanced, Automatic) or 8 frames (Quality, Ultra Quality).
- **Slider drags.** Dragging the density or rain slider resets the history every frame while it moves.
- **First-use compile.** With a cold browser shader cache, the temporal programs add about 15 s to the first page load (Balanced saved) or cause one pause of about 16 s when switched on mid-session (measured below). With a warm cache the page loaded in under 0.5 s.
- **Default setting.** Automatic is the default for every player without saved display settings; it used to be Off. Close tornado, night, lightning and power flash views were compared with Off on an Apple M5 Pro at 1920 x 1080: no smearing or lost cloud detail was seen, and the frame rate was 1.5 to 2.2 times as high. After a flash at night the cloud keeps a very faint glow (a few levels of 255) for some 20 frames. Not compared on other graphics cards. The first use still costs a one-time shader compile. The default is the one constant `TEMPORAL_DEFAULT` in game.js.

## Running the tests

From `D:\SUSWRF\patches\3.4.8`. Set `$env:PYTHONUTF8=1` and use `runtime\venv\Scripts\python.exe` for Python.

Node checks (no GPU):

```
node web/js/chase/cloudtemporal.js
node web/js/chase/cloudmotion.js
node tests/temporal.cjs
node tests/temporal_render.cjs
node tests/render_budget.cjs
node tests/loading.cjs
node tests/physics.cjs
```

What each one checks:

- The two module files run their own self checks.
- `temporal.cjs`: policy, jitter, resets, Automatic hysteresis, VRAM accounting, the motion rule, the reactive masks and static GLSL checks.
- `temporal_render.cjs`: that the Off-path cloud shader is byte-identical to 3.4.7, the test anchors, loading without the modules, and sampler counts.
- `render_budget.cjs`: also covers the cloud resolution caps.

GPU harness (Windows, NVIDIA, headless Edge on D3D11). `--mode` is the simulation priority (auto, sim, off). `--temporal` and `--cloud-scale` set the temporal clouds. Paths: stationary, under, drive, yaw, tornado, distant, zoom, teleport.

```
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --nested --detail ultra --path stationary --temporal off --output off.json
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --nested --detail ultra --path stationary --temporal balanced --diag --output balanced.json
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --nested --detail ultra --path tornado --temporal quality --model-idle --closed-speed 1 --no-dynres --scale 1 --fps 60 --seconds 12 --output tornado_q.json
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --path yaw --temporal auto --diag --debug-view rejected --shots 3,8,15 --shot-dir shots\yaw_dbg
```

Other useful options:

- `--res 1920x1080`
- `--seed N`
- `--spinup N`: more model steps for a mature storm.
- `--model-idle`: draws without stepping the model, for clean GPU timing. Gives no retention figure.
- `--fixed-dt`: a deterministic camera per frame, for A/B captures.
- `--web DIR`: serves another web folder.

Use separate runs for images and timing, because captures stall frames.

Visual comparison against Off. Capture both with the same seed, path and options, then compare:

```
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --nested --detail ultra --path drive --model-idle --closed-speed 1 --no-dynres --scale 1 --fixed-dt --temporal off --shots 6,6.001,6.002,6.003,6.004,6.005 --shot-dir shots\drive\off --tag drive
runtime\venv\Scripts\python.exe -m tests.chase_gpu_temporal --nested --detail ultra --path drive --model-idle --closed-speed 1 --no-dynres --scale 1 --fixed-dt --temporal balanced --shots 6,6.001,6.002,6.003,6.004,6.005 --shot-dir shots\drive\balanced --tag drive
runtime\venv\Scripts\python.exe tests\temporal_compare.py shots\drive\off shots\drive\balanced --seq --json shots\drive\balanced.json
runtime\venv\Scripts\python.exe tests\temporal_compare.py --selftest
```

Closely spaced `--shots` times give consecutive frames.

`temporal_compare.py` reports these per frame:

- PSNR and SSIM;
- mean and p99 absolute error;
- a spectral peak ratio that flags a regular low-res grid pattern.

With `--seq` it also reports:

- flicker, as a ratio against the reference;
- static_flux: change where the reference is static, which shows smearing and crawling;
- lag_error: error concentrated where content just moved, which shows trails.

Use `--mask` or `--crop` to limit the region. `--min-psnr`, `--min-ssim`, `--max-flicker-ratio`, `--max-ghost` and `--max-periodic` make it exit with code 1 when a threshold is broken.

## Measured results

All runs: NVIDIA RTX 4070 Ti 12 GB, Windows, headless Edge (ANGLE, Direct3D 11), `tests/chase_gpu_temporal.py`. "GPU ms" is render.js's own whole-frame timer query (the clouds are about 95 % of it in 3.4.7). Model speed retained divides the model's speed with Chase drawing by its speed with Chase closed, measured in the same run. Short runs (15 s); retention moves by several points between identical runs, so treat differences under about 4 points as noise.

### Live model with an Ultra tornado zoom (3 nests), 1280 x 720, mature storm (`--spinup 300`)

Mean of two runs each (interleaved order). Frame rate is set by the Local simulation priority cap (45 FPS in Automatic with a tornado zoom, 30 in Simulation Priority), not by the GPU.

| Local priority | Temporal clouds | Cloud samples | GPU ms per frame | vs Off | Model speed retained | Avg FPS | 1 % low FPS |
|---|---|---|---:|---:|---:|---:|---:|
| Automatic | Off (3.4.7) | full | 2.98 | | 83.9 % | 45.0 | 37.4 |
| Automatic | Balanced | 729 x 410 | 2.46 | -17 % | 87.8 % | 45.0 | 38.7 |
| Automatic | Performance | 544 x 306 | 2.11 | -29 % | 88.2 % | 45.0 | 38.7 |
| Automatic | Automatic | 816 x 459 | 2.61 | -12 % | 85.8 % | 45.0 | 34.8 |
| Simulation Priority | Off (3.4.7) | full | 1.61 | | 92.2 % | 30.0 | 25.3 |
| Simulation Priority | Balanced | 643 x 362 | 1.79 | +11 % | 93.4 % | 30.0 | 25.2 |
| Simulation Priority | Automatic | 643 x 362 | 1.83 | +14 % | 93.6 % | 30.0 | 25.0 |

### Same at 1920 x 1080 (one run each)

| Local priority | Temporal clouds | GPU ms per frame | vs Off | Model speed retained | Avg FPS | 1 % low FPS |
|---|---|---:|---:|---:|---:|---:|
| Automatic | Off (3.4.7) | 5.96 | | 70.5 % | 45.0 | 39.0 |
| Automatic | Balanced | 4.17 | -30 % | 79.7 % | 45.0 | 39.8 |

### Model idle, mature storm in view, fixed scale 1.0, 60 FPS cap, 1280 x 720 (earlier build, before the review fixes)

| Temporal clouds | GPU ms per frame (mean) | Low-res march ms | Resolve ms |
|---|---:|---:|---:|
| Off, two runs | 6.54 / 7.44 | | |
| Performance | 5.12 | about 3.9 | about 0.45 |
| Balanced | 5.52 | about 4.5 | about 0.4 |
| Quality | 5.16 | | |

The cloud march does not shrink in proportion to its pixel count (Performance marches a quarter of the pixels but takes over half the time). The GPU's clock also drops under this light load, which inflates per-pass timings. The live-model tables above are the better measure.

### Start-up (Balanced, 1280 x 720)

| Case | Page init | Longest frame after start |
|---|---:|---:|
| 3.4.7 web, fresh browser profile | 22.6 s | |
| 3.4.8, Off, fresh profile | 21.9 s | |
| 3.4.8, Balanced saved, fresh profile | 36.5 s | 30 ms |
| 3.4.8, Balanced saved, same profile second launch | 0.46 s | 31 ms |
| 3.4.8, switched on after start, fresh profile | 21.9 s | one pause of 15.9 s, 24 s after start |

### Visual checks

- Mature supercell, stationary camera: Balanced and Performance against Off (3.4.7 path, frame blend 0): SSIM 0.996 or higher on every frame; static flicker 0.02-0.04 luma; flicker ratio against Off 1.14 or lower.
- Yaw, zoom, drive, teleport paths against Off with blend 0: SSIM 0.996 or higher; no ghost trails. Moving cloud outlines differ by a 1-2 px rim. A teleport resets cleanly.
- Horizon: a blinking white line at the cloud-base horizon (first build) was fixed. A 1 px row at the cloud and ground boundary can still be drawn about 22 luma darker on some frames (dark on dark).
- A parked car 30 m in front of the camera: SSIM 0.9992 against Off in the car's region (no halo).
- The real Chase page (live model, trees, power lines, car) loaded and drove with Balanced active and no script errors.

### Not measured

Night and lightning, a close tornado funnel (the test storm did not produce a visible funnel in view), rain-wrapped and multiple tornadoes, accelerated replay, multiplayer driving with temporal on, five-minute and one-hour stability runs, and GPUs other than the RTX 4070 Ti.

### Against the development targets

- Volumetric GPU time: 17-30 % lower in Automatic (target 30-50 %); no gain in Simulation Priority at 75 % render scale.
- 60 FPS in Automatic: not reached. The frame rate is capped by the priority policy at 45 FPS with a tornado zoom; the GPU frame is about 2.5 ms.
- Simulation speed retention: Automatic 84 % to 88 % (target 90 %); Simulation Priority 92-94 % (target 95 %), within run-to-run noise of 3.4.7.
- Extra video memory (the stats' own estimate): 19-26 MiB at a 1280 x 720 window (at the render scales the priority chose) and 56 MiB at 1920 x 1080 Balanced.
- Atmospheric physics and nest resolution: unchanged.
