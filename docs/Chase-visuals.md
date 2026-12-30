# Chase visuals in SUSWRF 3.4.8

> 3.4.10 changed the clouds again. See [Cloud rendering in 3.4.10](Clouds-3.4.10.md); where the two differ, that one is right.

This revision updates the regular 3.4.8 release. The renderer consumes the existing atmospheric fields and track data. It does not change the model, tornado detection, nesting, vehicle dynamics or network messages. Outside the Chase web code, `arhtmodelviewer/volume.py` prepares the cloud volumes that Chase draws, and small additions to `server.py` and `runahead.py` answer the field probes' air requests. Native clouds remain the default. Native and temporal modes share the revised lighting and density code, so Off no longer reproduces the 3.4.7 picture exactly.

In this document, "original" is 3.4.8 before any visual update and "first update" is the earlier visual revision that this one replaces.

## What changed

### Tornadoes between weather updates

- Two weather snapshots are now mixed as amounts of water, not as logarithmic codes. Mixing the codes thinned a moving funnel halfway between snapshots, so it faded and reformed.
- The mix follows the vortex: each point is traced along the resolved wind from both snapshots, and the travel of the rotation itself is estimated from the low-level vorticity.
- A blend interrupted by a new packet restarts from the picture on screen. Nests that appear, disappear or change resolution cross-fade.
- When a nest is recentred on its tornado, the area of fine cloud detail glides to the new place. Before, it moved in one frame and a long stretch of cloud base jumped with it.
- When priority mode changes the amount of detail, the cloud keeps the finest grid scale it has had, so its edges no longer shift.

There is no forced condensation, synthetic funnel or minimum tornado lifetime. Between updates the wind transport is an estimate and cannot recover evolution that was not saved.

### Contour rings, stair steps and grain

- The display resampler interpolates cloud outlines between model levels by shape, which reduces horizontal steps on funnels. This affects only the picture. The model's own data is not changed.
- Relief shading uses a centred difference along the sunlight and applies to direct light only.
- Cloud edges are eroded where they are thin, which restores texture without the old rings or a general blur.
- A funnel in front of the sun is shaded from its nest's own data, so it stands out more clearly.
- Leading-edge probes no longer count tornado dust twice. That was the cause of the white speckling.
- Inside a tornado's thick dust, the ground close to you no longer breaks up into dots. The dust before the first sample of each ray was left out, by a different amount for every pixel. It is now counted, and the steps follow the thickness of the dust.

### Horizon

The rebuilt image now takes the ground distance on each pixel's own ray. Taking it from the nearest sample made one row of the horizon flash under a low sun.

### Dust, debris and precipitation

- Debris is launched around the tornado, follows the finest wind available and uses the full elapsed time in fast replays. The earlier 100 ms limit per frame is gone.
- Dust no longer ends in a hard rectangular edge.
- Rain and snow share one wrapping volume, and camera cuts clear stale rain motion.

### Field probes and jumping

- Press 2 to put a probe down (at your feet on foot, behind the car when driving) and 2 beside it to pick it up. Up to six at a time.
- A probe records the wind, gust, temperature, dewpoint and, where the run has it, pressure of the model's own air at its place, once a second. Shift+2 saves the records as a CSV file.
- Press 3 to look through the camera of the first probe, again for the next, and then back to your own view. The camera faces the nearest tornado unless you turn it. C or F also leaves it. Rain and wind on the screen are those at the probe.
- Probes are visible only to you. They stay where they are put, whatever the wind; cars pass through them. Detailed scenery loads around the car, so it is coarser at a probe far away, and the sound stays at the car.
- Jumping on foot no longer counts as being lofted. The fall speed of the landing was being read as an updraft. Strong winds still knock you down and carry you off.

### Speed

Each display volume carries the distance to the nearest cloud or rain, and rays skip empty air by that distance. The distances cover both ends of a blend, every nest and the reach of the procedural detail. This removes work on empty air only. Model accuracy, tornado resolution and simulation priority limits are unchanged.

## Benchmarks

RTX 4070 Ti, 1280 x 720. Median GPU time per frame in ms, lower is better. The three versions were interleaved within each run.

| Scene | Clouds | Original | First update | This update | Against original |
|---|---|---:|---:|---:|---:|
| Whole storm, camera turning | Off | 2.71 | 3.08 | 2.43 | -10 % |
| Live nested storm, 5 km | Off | 2.44 | 1.93 | 1.48 | -39 % |
| Live nested storm, 1.8 km | Off | 3.20 | 2.28 | 2.23 | -30 % |
| Mature tornado, 4 km | Off | 4.25 | 3.58 | 4.12 | -3 % |
| Mature tornado, 1.5 km | Off | 4.38 | 4.09 | 4.98 | +14 % |
| Ultra zoom, 4 km | Off | 4.17 | 4.43 | 2.55 | -39 % |
| Whole storm, camera turning | Balanced | 1.90 | 2.34 | 1.67 | -12 % |
| Live nested storm, 5 km | Balanced | 1.84 | 1.81 | 1.29 | -30 % |
| Mature tornado, 4 km | Balanced | 2.69 | 2.63 | 2.83 | +5 % |
| Ultra zoom, 4 km | Balanced | 2.63 | 3.06 | 1.62 | -38 % |

A second Off session in a different order agreed with the first within 5 %. With live weather updates in the Ultra scene, the mean was 4.16 ms for the original, 4.50 ms for the first update and 2.66 ms for this one. The 95th percentiles were 4.8, 5.1 and 4.6 ms, so the slowest frames gained little.

These timings were taken before the last three fixes (the gliding nest detail, the horizon during lightning and the dotted ground in dust). The dust fix made no measurable difference in two dust scenes at 1280x720 (6.1 to 7.2 ms with it, 6.0 to 6.9 ms without). While a nest glides, slightly less empty air is skipped.

Simulation speed while the game drew at 60 fps, as a multiple of real time (three runs each in changing order, 1280x720):

| Clouds | Original 3.4.8 | First update | This update |
|---|---:|---:|---:|
| Off | 1.91 | 1.73 | 2.27 |
| Balanced | 2.05 | 2.19 | 2.52 |

Each run covered only three or four model steps, and equal runs differed by up to 60 %. The table shows no slowdown; it does not prove a speed-up.

The clear distances add a calculated 18 to 32 MB of graphics memory.

## Suggested settings for an RTX 4070 Ti

- Temporal clouds: Automatic (the default) or Balanced. Use Off if you prefer the direct image and have GPU time to spare.
- Local simulation priority: Automatic. Use Simulation Priority if the model falls behind with an Ultra tornado zoom.
- Cloud resolution: Match mode.

## Known issues

- The detached, box-shaped dark slabs reported in play were never reproduced here. Several possible causes were fixed, but that report is not proven solved.
- A close view of a mature tornado costs more GPU time than before.
- Chase replays, the live tornado view and CPU-only runs still use the older, stepped volumes. Rain edges can also look stepped, and a square edge can show in the fill round a funnel.
- Cloud undersides are smoother than in the original.
- The lowest part of a funnel can still be lost in low sun glare. With Balanced clouds, short bright or dark dashes can appear on the horizon in fast pans under a low sun (3 of 9 test frames by the first count; a stricter one in 3.4.9 found a wrong segment in 9 of 9, and in 8 of 9 fainter ones after its fixes).
- With temporal clouds off, a lightning flash reaches the cloud one frame late and leaves a faint afterglow for about three frames. A very close flash turns the whole cloud white in every mode.
- Funnel edges can look slightly ragged halfway between snapshots.
- Debris stayed low in 3.4.8; 3.4.9 adds the missing updraft near the ground. Its drag values, and that updraft's strength, are estimates.
- Unlit night clouds are darker than in the original (mean brightness about 5 instead of 9 out of 255 in the test scene).
- Large debris that flies right past the camera still shows as flat, straight-edged panels.

Not tested: a condensed funnel in a complete live game, multiplayer visuals, other GPUs, long sessions, and hail and snow on screen.

## How to repeat the checks

Run from the extracted 3.4.8 directory with the project Python environment, one GPU test at a time. To compare another version, append `--web` with the path to its web folder.

```powershell
$py = '.\runtime\venv\Scripts\python.exe'
& $py -m tests.live
& $py -m tests.test_cloud_outline
& $py -m tests.chase_gpu_temporal --seconds 8 --spinup 260 --temporal off --path yaw --output parent.json
& $py -m tests.chase_gpu_temporal --test-storm --temporal balanced --init-hint --res 1280x720 --seconds 8 --shots 0.5,0.516,0.533,1.5,2.25,2.45,2.8,3.5,4.5,4.516,4.533,5.5 --shot-dir captures --output storm.json
```

The other `.cjs` files in `tests` run with Node.js. `chase_mature.py` renders the mature tornado scenes and `chase_compare.py` compares two sets of captures.

[Compare the matching screenshots](Chase-comparison.html). They use a fixed Chase-Test storm: a wedge at 2700 s and a cone at 650 s. Rain and dust timing can vary slightly between captures.
