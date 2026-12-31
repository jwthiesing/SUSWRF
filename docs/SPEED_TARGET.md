# Speed target: dynamic resolution

**Domain tab → Run speed & frames → Speed target** (with **Grid → Auto (for the speed target)**). You choose how fast
you want to watch, for example 1× (real time). The run then spends its GPU time where it matters: a coarser grid over
everything, and finer tornado zooms locked onto the storms about to produce tornadoes. The code is in
`arhtmodelviewer/speedgov.py`.

## At launch: the grid

The run's grid is one spacing for all its patches and can't change during the run, so with **Auto** it is picked at
launch. It's the finest preset predicted to run at the target on 60 % of the time (`BASE_SHARE`), which leaves the
rest for zooms, radar and frames.

- **The prediction:** each patch cell's work per model second (levels ÷ the grid's time step) × the storms' area ×
  this card's cost of one cell-level step.
- **The storms' area:** a fixed domain's own area. Otherwise each planned storm counts as an 80 km × 80 km patch; set
  the number with **storms** (0 = the Weather tab's max storms in synoptic runs, else 6).
- **The card's cost:** measured during every run with a speed target and saved per GPU in `output/perf.json`. The very
  first run uses a guess (`K_DEFAULT`), so its grid may be off; later runs use the measurement.

The Log lists every grid's predicted speed and the one picked.

## During the run: what it can change

- The run is capped at the target speed.
- The auto tornado zoom is turned on. It still decides **where**: the storm a few minutes before tornadogenesis.
- About every 20 s the governor splits each model step's real time (with the speed cap's sleeping left out) into:
  - the grid's,
  - the zooms' (all their nest levels),
  - everything else (radar, frames, warnings…).

**Falling behind** (over 1.08× of the time a step may take, two looks running), cheapest change first:

1. **Zoom detail:** down to the next detail that actually costs less (a smaller box can make a finer detail cheaper).
2. **Number of zooms:** one of the auto zoom's zooms comes off.
3. **Domain:** patches fit their storms closer. Their margins, the trigger distance to the edge, the smallest patch
   and the quiet time before a patch retires go to ×0.85, then ×0.7. Patches re-fit as the engine re-places them.
4. **Grid:** after three looks running, coarsened 2× (**…and the grid** ticked; at most every 10 minutes; never coarser
   than 3 km).
   - **Same vertical levels:** the base state and every column's structure stay the same.
   - **Patches rebuilt:** every patch is rebuilt on the new grid with its air block-averaged onto it (winds averaged
     along the faces; terrain fields as full values, like nest feedback; integer fields nearest). Every carried
     array moves, including the physics driver's.
   - **All or nothing:** all new patches are built before any old one is released, so a failure leaves the run as it
     was.
   - **Afterwards:** the zooms and refinement nests are rebuilt and put back on their storms. The swaths keep what
     each spacing recorded. The rollback checkpoint and per-patch memories reset.
   - **Cost:** about 8× less work. The zooms keep their fine detail: their own nests are snapshotted before the regrid,
     and the rebuilt ones are seeded from them (`nest.Nests._seed_from_snapshots`, from v2.3).
5. If the grid can't coarsen any further and it's still too slow, it says so once.

**Room to spare** (under 0.8×): margins back first, then the grid refined back 2× toward the one the run started on
(interpolated, at most every 10 minutes, only if predicted to need under 60 % of the time allowed: 8× the grid's
work), then the zooms. **Detail comes first:** the zooms reach **High** (enough to resolve a tornado) before the auto
zoom is let onto a second storm. Each upgrade has to fit within 90 % of the time allowed by its predicted cost (each
zoom level's cells × layers × sub-steps, priced at the zooms' measured cost), and another storm is only allowed once
the zooms already running have been measured.

Changes are at least a minute apart. Zooms you place by hand are never removed.

**One control, and your choices win:**
- **Speed cap:** while the speed target is on, the speed cap (Domain tab, or the live one on the map bar) *is* the
  target. Setting it to 5× retargets the governor to 5×, and it gives up detail until the run keeps up. "As fast as
  possible" (no cap) leaves the target where it was, and the Log says so.
- **Zoom detail:** a detail you pick by hand becomes the most it will refine to. It may still go coarser when the run
  falls behind.
  - **One zoom:** its own menu, or the detail it was placed at, sets that zoom's ceiling only.
  - **All zooms:** the toolbar's detail menu sets every zoom's ceiling, and the **zooms up to** menu shows it.

## Each zoom its own detail

Every tornado zoom has its own chain of nest levels: its own spacings, box and detail. Each running zoom has a small row
beside the zoom tools: **#n**, its detail menu, and **✕** to remove it. Changing a zoom's menu changes that zoom alone,
and the others carry on untouched. The toolbar's detail menu still sets every zoom at once. The zooms' chains hang side
by side (`nest.Siblings`) at the run's root, or inside its refinement nests if it has them. With **overlap nests** on,
their nests are still stepped together on the GPU. Feeding back into the run's patch stays one nest at a time, since two
zooms may sit in the same patch.

The speed target manages each zoom separately:
- **Falling behind:** it coarsens the zoom whose step down saves the most; on a tie, the newest, because the oldest is
  usually the auto zoom's first, tornadic storm.
- **Room to spare:** it refines the oldest zoom first, never past that zoom's own ceiling.
- **New storms:** a new storm's zoom starts at the finest detail the time left holds.
- **Another storm:** allowed only once every zoom has reached High or its own ceiling.

A regrid puts every zoom back at its own detail, with its ceiling, seeded from what it had resolved.

**By hand:** **Grid 2× coarser now** and **Grid 2× finer now** in the same place regrid a running run immediately (the
finer one asks first: about 8× the work and 4× the patches' GPU memory). They're handy for trying the regrid on its
own.

## Storm-sized patches

Every patch cell is stepped every model step, so the run's cost (and memory) follows the patches' total area. With
**Storm-sized patches** (Domain tab, on by default, switchable live) each storm gets its own patch, only as big as it
needs:

- **What holds space:** a storm's core, meaning an updraft over 6 m/s between 1.5 and 9 km, or precipitation over
  1.5 g/kg (~40 dBZ). Light rain, anvil fallout and old outflow count only within 25 km of a core. Before, any rain
  over 0.1 g/kg or any cold pool anywhere in the patch held it open.
- **Trim:** the space its storms left behind them goes once a side has 16 km more room than they need, for 2 min,
  if trimming saves 12 % of the patch. Before, this waited until the whole patch was 1.5× too big for 5 minutes, which
  a patch 30 % too wide on one side never reached. The leading side keeps 10 minutes of storm motion (15 usually).
- **Rounding:** a patch's size is made a multiple of 16 cells (the kernels are reused by shape), the extra shared
  out on both sides; before, each edge was pushed out to the 16-cell world grid, up to 16 km more a side at 1 km.
- **Re-fits on the GPU:** with room on the card for both at once, a re-fit builds the new patch beside the old one
  and fills it on the device instead of through host memory, so following the storms closely stays cheap.
- **Split:** a patch splits into one patch per storm (each with its margin, room ahead and minimum side) when
  that covers at most 80 % of one patch fitted to all its storms. Storms are told apart by their cores: cores more
  than ~40 km apart (`STORM_GAP_KM` 20 each way) are separate storms, a storm start settling in is a storm of its own,
  and the rain and outflow round them go to the nearest storm. A nest goes whole with the storm it's on. The storms'
  patches may overlap (see below). A patch may split 3 minutes after it was made, whatever its re-placements since.
- **Merge:** storm-sized patches that overlap are merged only when the overlap is 60 % of the smaller patch;
  otherwise they stay overlapping. A new storm start gets its own patch beside its neighbours.
- **Margin:** the patch's edge relaxation zone plus 12 km beyond its storms' rain and outflow (28 km at 1 km, 36 km
  at 2 km, 20 km at 500 m), never more than the usual margin. An edge inside a neighbour takes its air from it anyway.
  The minimum side is 0.75× the usual (72 km at 1 km). The speed target's margin scale comes on top, never below 0.6×.
- **Retire:** a patch with no core left retires after 15 min (20 before).
- **Initiation:** a storm start (a bubble, a dryline tower) still gets a patch round it for its first minutes, because
  storms can only form where the model runs. A dryline's initiating round still starts as one long patch over its
  towers. Once the round has sorted itself out, the failed towers stop holding it and it comes down to the storms
  that lived.

The margins themselves are unchanged (45 km at 1 km); the speed target can still tighten them (×0.85, ×0.7) when it is
short of time.

Offline, a dryline like the screenshot's (a 240×400 km patch along a NNW-SSE line: three storms close together in
the north, two small cells mid-line, a supercell in the south, a tower just started, all moving 15 m/s): it split at
model minute 2 into three patches, 84k cells counting overlaps, against 134k as one patch (it also grew to hold them
all).

Over 2 model hours with storms moving 15 m/s (1 km grid): a single supercell averaged 16.4k cells a level (27.2k
without storm-sized patches), and a line of five touching storms like the dryline screenshot 56.3k (83.2k). Each took 5
re-fits.

What still sets a storm-sized patch's size, and why it stays: the rain and outflow within 25 km of a storm's core
(the forward-flank rain and its cold pool feed the storm's low-level rotation), the 28 km margin beyond them (twice
the 16 km edge relaxation), 10 minutes of storm motion ahead, a storm start's own space for its first 10 minutes,
and storms whose cores are within ~40 km of each other kept in one patch.

Earlier offline run (stand-in activity maps, 1 km grid, before the tighter margin): a 272×512 km patch with one living supercell at its north end and nine
dead towers' leftovers down the line was trimmed to 160×160 (18 % of the cells; without this, 160×592). With a second
living storm 420 km south, it split straight into 176×192 and 160×160 (43 %; without this, one 192×592 patch).

### Overlapping patches

Patches are still merged or kept side by side where that works. When they do overlap, they're simulated as one
(`arhtmodelviewer/overlap.py`).

**Ownership.** Each shared cell belongs to the patch it's deepest inside (of all the patches covering it), so the overlap splits along its middle and
each patch's edge zone inside the other belongs to the other. Cells under a nest belong to the patch the nest is
stepped in, which is also the deeper one.

**Each step:**
1. After the dynamics and the storm forcing, the shared cells of both patches' carried arrays are kept.
2. After the edge relaxation, each shared cell is set to its owner's kept value in both patches. The relaxation
   toward the environment is undone on the seam, since that's inside the run, not at its edge.
3. After the nests' feedback, each shared cell is set to its owner's value again.

**Counting.** Storm tracks and each patch's activity only count shared cells in their owner, so a storm in an overlap
is tracked once and held by one patch.

**Where overlaps now happen instead of losing storms:**
- Two storms' patches meet and one patch for both would be over the size limit. Before, they were merged onto the
  strongest storm and the other storms were dropped.
- With storm-sized patches, one patch for both would be mostly empty.
- A storm start beside patches at their size limit. Before, it was refused.
- A patch moved by hand onto another, when one patch holding both would be too big. Before, the move was refused.

Offline (CPU stand-in):
- The overlap split along its middle.
- Both patches were equal there, staggered faces included, with the relaxation undone on the seam and kept at the
  real outer edges.
- A blob carried 90 cells across the seam arrived intact (1.000, against 0 without the exchange).
- A storm in the overlap was counted in one patch only, and a nest went to the deeper patch.
- Two storms 110 km apart with a 160 km size limit kept their own patches, overlapping by 50 km.

The exchange copies only the shared cells, about twice per step. It hasn't run on a GPU yet.

## What a tornado zoom costs, and sharing the time

On a 1 km grid, from the speed target's own cost model (cells × levels × sub-steps per base step):

| Zoom | Finest grid | Cost per base step | ≈ storm-sized patches (~128 km) |
|---|---|---|---|
| Medium | ~200 m | 3.2 M | 4 |
| High | ~110 m | 5.6 M | 7 |
| Ultra | ~55 m | 22.4 M | 27 |

Most of an Ultra zoom is its finest level: 55 m, 108² cells on 78 levels of its own, 18 sub-steps per base step
(16.4 M of the 22.4 M). So with several zooms, which storm gets the 55 m decides the speed far more than the patches
do. With one Ultra zoom at about 1.3× real time, Ultra + 1 High comes to about 1.05×, Ultra + 2 High about 0.85×, and
3 or 4 High about 1.7× or 1.3×.

The speed target shares the time by importance (`sim.Simulation.zoom_importance`):
1. A zoom you put on by hand.
2. A storm with a tornado on the ground.
3. Vrot at tornado strength.
4. Genesis imminent by the auto zoom's trend (within twice its lead).
5. Otherwise, the storm's low-level rotation as a fraction of tornado strength.

Before it coarsens anything, the speed target shrinks a zoom box that is bigger than its detail's usual one (Ultra
6 km, High 10 km), 20 % a side at a time, keeping the detail: a 10 km Ultra box costs ~2.8× a 6 km one. With room
again, the detail comes back first, then the box grows back. It never goes past the box the zoom was put on with,
never under the detail's usual box or what its vortex core needs. A zoom's chip is dashed while its box is smaller
than asked. On the profiled RTX 3060 run (Ultra 10 km + two High 5 km, 0.55× measured): replayed on its measured
costs, 10 → 8 → 6.4 → 6 km in 3 minutes and 0.97× real time, every zoom at its detail.

Then the least important zoom is coarsened first and the most important refined first. Zooms go no coarser than **zooms
from** (Medium, ~200 m, by default); past that, the least important auto zoom comes off.

**Profile 60 s** (Domain tab, Run speed) measures where each model step's time goes on your card, and saves the
result to `output/profile-*.json`.

## Real-time chase (dynamic time scaling)

For chasing at true real time: **Real-time chase** in the Domain tab (Run speed), or in chase mode's settings (host PC
only). It turns the speed target on at 1× and tunes it more finely:

- **Looks:** every ~10 s instead of 20 s, judged over the last 4 looks (~40 s). The radar rebuilds and map frames come
  in bursts, so a single short look reads too fast or too slow depending on whether one fell in it.
- **Band:** the run's own speed (sleeps left out) is kept between about 1.03× and 1.2×, so it always has a little in
  hand. Changes wait 30 s instead of 60 s.
- **Trim:** between those changes, and with no rebuild, the radar fields (and the auto zoom's looks, which ride on them)
  are refreshed less often while the run is short: every 20 s of model time up to 45 s. They go back to 20 s once
  there is room.
- **Catch-up:** when a step runs long (a new zoom being built, a heavy moment), the pacer makes the dip up. The run goes
  a little over 1× until the model's clock is back with the wall clock, up to 20 s behind (`RT_CATCHUP`). A longer
  stall, such as a regrid, is let go rather than raced through.
- **The car:** chase mode's car always drives in real time. When the card can't keep up, storms move a little slower
  relative to you. The HUD reads `real-time chase · model 0.98× · 4 s behind`.
- **Off:** setting the speed cap or the speed target to another speed turns it off. Turning it off puts back what it
  turned on: if the speed target was off before, it goes off again with the earlier cap. The grid and the zooms stay
  as they are.

The state is in `/api/state` as `realtime`: on, `speed` (the model's real speed), `lag_s`, `capacity` (what it could
run uncapped) and `fields_every`. It can also be switched with `POST /api/run/realtime {"on": true}`.

Offline (fake clock and GPU, a 3 h run building to 5 storms, a radar rebuild costing 0.6-3 s, a new zoom stalling 4 s):

| Fake card | Usual speed target 1× | Real-time chase |
|---|---|---|
| Fast | 0.97×, 11 % of 20 s windows at 0.97× or better | 1.000×, 100 %, at most 3 s behind |
| Medium | 0.89×, 0 % | 1.000×, 100 %, at most 3 s behind |
| Slow | 0.83×, 0 % | 1.000×, 95 %, at most 9 s behind (the zooms coarsened, then taken off) |

### Storm-paced

Real-time chase's second mode (**Storm-paced** beside the switch, with **fast up to** 4-60×, 16× by default; in chase
mode, **Real-time chase: Storm-paced**). The run is fast while nothing much is happening and slows down as the storms
get closer to producing a tornado, reaching 1× just before tornadogenesis.

At each look of the warnings (about every model minute), every storm gets a readiness from 0 to 1
(`arhtmodelviewer/stormpace.py`):

| Stage | Readiness | From |
|---|---|---|
| Storms growing | 0-0.2 | Updraft strength × age, against a mature storm's (the auto zoom's AZ_W, AZ_AGE) |
| Storms mature | 0.25-0.55 | A mature storm's low-level Vrot climbing toward 70 % of tornado strength |
| Rotation tightening | 0.6-0.99 | How close Vrot is to tornado strength, or how soon its trend gets there (the auto zoom's estimate), whichever is further along |
| Tornadogenesis imminent | 0.97+ | The trend reaches tornado strength within the auto zoom's lead (~2/4/7 min by its sensitivity) |
| Tornado | 1 | Vrot at tornado strength, or a tornado on the ground |

- **The cap:** the readiest storm sets it, `fast ^ (1 - readiness)`, rounded down to a step (1, 1.25, 1.5, 2, 2.5, 3,
  4, 5, 6, 8, ...). With 16×: about 16× before storms, 12× as they grow, 6× as they mature, 4-5× with a weak
  mesocyclone, 3× as the rotation passes 70 % of tornado strength, then 2×, 1.25× and 1×.
- **Slowing down and speeding up:** it slows at once. Once genesis looks imminent, or there's a tornado, 1× is held for
  10 model minutes. After that it eases back up over ~20 model minutes, unless another storm is getting ready.
- **Resolution:** the speed target keeps budgeting for 1× the whole time. The fast part never coarsens the zooms, the
  patches or the grid; it just runs as fast as the card allows, up to the cap. So a fine grid may run below the fast
  speed early on.
- **Display:** the HUD reads `storm-paced · storms mature · model 5.8× (up to 6×)`, and at 1× like real-time chase.
  The Log notes each stage change.
- **Turning it off:** a 1× speed cap by hand turns the pacing off (the run is held at 1×); any other cap turns real-time
  chase off.

Scripted test (two supercells, the card able to run 40×): four model hours took 92-102 minutes of wall time instead
of 240. About 1 minute went to growing storms, 26 to mature storms, 14 to tightening rotation, and the rest at 1× from
4 minutes before each tornado until 10 minutes after it ended.

## Tested offline

These checks used simulated runs with a fake GPU, a fake clock, and storms appearing every 20 minutes.

| Fake card | Result |
|---|---|
| Fast | Ends at 1.01× with four ultra zooms. |
| Medium | Keeps one ultra zoom at about 1×. |
| Slow | Coarsens ultra → high → medium, then removes the zoom, then reports the grid is too fine (on the first-run guess). |

Ladder check (a slow fake card, storms building to 8 and dying back to 2): zooms ultra → high → medium → off, patch
margins ×0.85 → ×0.7, then the grid 350 m → 700 m. Then margins back, one zoom back on, refined to high as the storms
died off. The fast card never needed the grid or the margins.

The transfer maths checks out (CPU stand-in): exact 2×2 block means and face means, integer fields kept, a smooth field
interpolated back within 0.3 % of its range.

In every run the governor's measured costs matched the fake card's within 1 %. **The regrid has not run on a real GPU
yet:** try **Grid 2× coarser now** on a running run first.
