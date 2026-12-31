# 3.5.4.10 | Soundings that follow the ground

### Runs

- With real terrain on, the lowest part of the sounding now follows the ground. High ground used to start with the colder, windier air from higher up in the sounding, so stations there read too cold and too windy.
- In a 2-hour test over West Texas, the average wind near the ground started at about 12 kt. It used to start at 26 kt. The air started 2 °C warmer.
- A sounding with no surface height keeps its surface level. The height is worked out from the pressure and temperature of the levels above. The surface level used to be dropped.

### Main page

- The sounding panel and the sounding editor warn you when the surface height is missing, is 0 m, is more than 100 m off the ground at the map centre, or doesn't fit the surface pressure. The run's notes have the same warnings.
- The warnings update when you move the map centre.

### Known limits

- Moisture stays at its height above sea level, so high ground is drier than the sounding's surface.
- Ground lower than the sounding site still uses the site's height.
- One sounding can't match every station. In the 3 May 1999 setup, Amarillo now starts at 24.0 °C and 11 kt; it really had 21.7 °C and 17 kt.
- The bundled OUN and ARHT soundings show the pressure warning. Their surface pressure is high for their height.
- This was tested without a storm. A full storm over real terrain hasn't been run with it yet.

# 3.5.4.9 | Clean skylines, better photos and riding with friends

### Runs

- SUS-WRF now uses ArWen 3.1.4, with a fix for the hail-aware Thompson scheme.

### Main page

- Editing a front changes that front. It could change a different one.
- The sea temperature map and the weather preview move with the map centre.
- After a run ends, the wind brush strokes, sounding pockets and surface lows you set up for the next run show on the map.
- Space presses the selected button. It used to start the replay.
- The "Custom" box for the live speed stays open while you type in it.
- A product that can't be loaded no longer leaves the last one on the map under its name.
- Dryline day switches off simulated weather, HRRR, snow, fire and hurricane mode.
- The side labels are no longer cut in half on small screens, and front names can be read in the light theme.
- Keys no longer act on the page behind an open window.
- The phone remote no longer shows the wrong radar picture, and says when it is offline.
- Several smaller fixes to lists, cards and boxes.

### Chase mode

- Hills have a clean skyline. Rays that just grazed a hilltop could miss it, which left the edge ragged and grainy.
- Lightning bolts more than 40 km away are drawn. Only their flash used to show.
- Photos have the lightning, rain, headlights, dust and distant storms that are on the screen.
- When another run takes over, the last run's clouds go at once. They used to fade into the new storm, or stay if both runs had finished at the same model time.
- When you ride with a friend, the storm, roads, radar, map and sound follow the car you are in.
- Getting out far from your own car, or teleporting during a ride, no longer leaves you stuck.
- Chat messages no longer go missing, and the minimap no longer shows an old run's radar.
- A small town no longer lights the night storm like a city.

### Spectator mode

- Passengers show with their driver on the map and in name tags.
- Players who are gone disappear after 6 seconds without an answer from the host.

### Known limits

- The clean skyline takes a little graphics card time over hills: about 1.2 ms more a frame on an RTX 4070 Ti at 1920x1080. A few stray dots can remain on steep mountains.
- Photos are still taken without the detailed map, so trees and ground look different from the screen.
- The first chase start can wait about 47 seconds while the graphics card prepares the clouds.
- The chase mode fixes were tested on one PC with the test drive storm and made-up hills, not in a real model run or with a friend over the internet.

# 3.5.4.8 | Cleaner clouds and real sunsets

### Runs

- "Follows the storms" now works from the start of a run with a physics package or with terrain on. The domain used to move at the Bunkers speed instead.
- You can now choose the grid motion with a physics package that has surface physics. It moves the domain.

### Main page

- The map and speed menus open with the same animation as the Layers menu.
- Menus you can't use right now are dimmed.

### Chase mode

- Clouds have far less grain. With temporal clouds on, close cloud edges came out clean in the test views. With them off, a faint trace is left.
- Clouds no longer turn white when the sun is low or has just set. Sunlight dims and reddens near the horizon, and cloud tops stay lit after the bases go dark.
- After sunset the sky goes from orange through pink to purple. It used to go straight to black.
- The sun sets fully. It used to stop 2 degrees above the horizon.
- The ground gets darker at dusk. It used to stay lit as if by day.
- Some bridges had walls and a roof over the road. They are gone.
- Long bridges no longer have a step in the road where two pieces of the map meet.

### Known limits

- Clouds take more graphics card time, most of all right beside a cloud edge. On an RTX 4070 Ti at 2560x1440 with temporal clouds on, it was about 0.5 to 2.5 ms more a frame.
- Right under a storm after sunset it is very dark.
- The clouds were tested on one PC, with the test drive storm and with still views of recorded storms. They were not tested in a full chase of a recorded run or with several players.
- "Follows the storms" was tested in runs of 20 to 25 model minutes, not in long ones.
- Bridges longer than about 2 km can still rise and dip gently. Outside the US, a long bridge in a dense city can still have a small step.

# 3.5.4.7 | Fourteen bug fixes

### Runs

- When a run goes back to its last checkpoint after a problem, the storms you placed since then come back. Nests and tornado zooms return at once. They used to stay away for up to 10 model minutes.
- If the graphics card has no room to change the run's grid, the run keeps its nests and tornado zooms.
- HRRR hours the run no longer needs are dropped from memory. A 48 hour run could hold about 5.6 GB of them.
- Hurricanes south of the equator start with the same balanced wind as northern ones.

### Soundings, warnings and maps

- Text soundings from the University of Wyoming load again.
- Two rotating storms close together no longer cancel each other's tornado warnings every minute.
- With terrain on, hills no longer show as deep low pressure.

### Main page

- Loading a setup while a run is stopping keeps the setup's OutbreakLab settings.
- Surface heating is no longer added twice to a sounding you changed in the editor.

### Chase mode

- One failed status check no longer swaps your storm for the test storm and sets your score to 0.
- A second run started soon after the first gets its building damage.
- If the elevation or the photo of a piece of the map fails to load, it is asked for again. It used to stay at sea level, or flat-coloured with no trees.

### Known limits

- The checkpoint and grid fixes were tested in one short run on one PC. The other fixes were tested with small checks, not in a full storm run or a drive in chase mode.

# 3.5.4.6 | No more freeze at the start of chase mode

### Chase mode

- Chase mode no longer freezes for about 2 seconds just after you press Go. In the test drive, the longest pause at the start went from about 2.07 seconds to 0.08.
- The clouds look the same. The map of empty sky that the fix touches matched the old one exactly in 61 comparisons.

### Known limits

- The fix was tested in Edge on one PC, with the test drive storm. It has not been tested on other graphics cards or with a real run.

# 3.5.4.5 | Smoother menus and windows

### Main page

- Menus and drop-down lists open smoothly from their button. The lists now match the light and dark themes.
- Sections in the setup panel slide open and shut. Click again partway and they turn round.
- Large windows, such as the sounding editor, grow out of the button you clicked.
- The tornado zoom panel slides in from the side.
- Questions and messages are now part of the page. They used to be the browser's own boxes. Each button says what it does, such as Stop run or Delete patch.
- Short messages close by themselves after a few seconds. Long ones stay until you close them.
- Tooltips, check boxes, sliders and the update note have a new look, and switching between light and dark fades.
- If Windows is set to show no animations, the page does not animate either.

### Phone remote

- The phone remote now looks like the main page.

### Known limits

- The new lists need Chrome or Edge 135 or later. Other browsers show their own lists.
- The phone remote still asks with the phone's own box when you stop a run.
- The new look was tested in Edge with saved data. It has not been tested during a real run, in Firefox or on a phone.

# 3.5.4.4 | Faster tornado zooms

### Runs

- Tornado zooms run faster with the same results. A High zoom took about 11 % less time per step on an RTX 4070 Ti, and a run with one storm and no zoom about 5 % less.
- The results did not change. Every model value matched 3.5.4.3 exactly in test runs of three storms, with zooms from High down to 1 m.
- If a later version of ArWen does not fit the faster code, the run goes back to the old way by itself.

### Known limits

- The speedup is for NVIDIA cards. AMD cards and processor mode run as before.
- It has been timed on one card only, an RTX 4070 Ti.
- Hurricane, winter and fire runs have not been tested with this version.

# 3.5.4.3 | Steadier cars and fewer freezes

### Chase mode

- Your car no longer gets thrown into the sky when the ground rises under it or you drive into a step.
- You can pass a car in the next lane without crashing into it. Cars now touch where their bodies do.
- The free camera stutters less when it flies fast. Grass and crops are planted over several frames, and only when the camera is near the ground.
- In thick forest, trees stand all round the car. They used to be mostly on one side.
- If you switch views while dragging the mouse, the drag carries on.

### Main page

- If you empty a map centre box, the last centre comes back. It used to break the map. A map centred on the equator now works too.
- An empty soil moisture box now uses the default.
- A boundary with no line is refused. It used to end the run.
- The About page lists the project's contributors, with links to their GitHub profiles.

### Runs

- Runs no longer freeze for seconds when a radar filter needs a new width. The filter's GPU code is now compiled only once.

### Setup

- Setup also downloads the hail-aware Thompson tables. All the tables together are now about 1.7 GB, up from about 800 MB.

### Known limits

- The new car handling has been checked with test scripts, not driven by hand.
- Multiplayer has not been tested with this version.

# 3.5.4.2 | A setup panel that opens from its icons

### Main page

- SUS-WRF opens with the setup panel folded to its icons, so the map has the room. It starts folded every time, even if you left it open.
- Click an icon and its panel opens with an animation: the settings nearest that icon arrive first. The **Launch run** card moves into its place at the bottom of the panel. Folding is quicker, and a click on the way turns it round.
- The map no longer jumps sideways when the panel opens or folds. The place you were looking at stays where it is.
- If your system is set to reduce motion, the panel opens and folds at once.

# 3.5.4.1 | Domains that stay still and an AMD setup script

### Main page

- **Keep the domain still** is a new checkbox for fixed-size domains, in the Domain tab. The domain stays in one place and only the nests follow the storms. Storms that reach its edge leave the run, so make it big enough for their whole path.
- A still domain sits on the map centre, or where you drew its shape. A dashed outline shows where it will be before you launch.
- Storms have to start inside a still domain. One placed outside it, or too close to its edge, is not started, and the run says why.
- Hurricane and winter runs ignore the checkbox.

### Updates

- If an update can't replace a file, the version you have now starts. It used to download the update again and again.

### AMD graphics cards (experimental)

- `Atmos-WRF-AMD.sh` is a new setup script for Linux and WSL2. It finds your card, installs what it needs, tests the card and starts SUS-WRF. Run the same command to start it again later or to continue a setup that stopped.
- The script installs new SUS-WRF releases when it starts, as the Windows launchers do. Your saved runs, setups and imported files are kept. If you downloaded the script before 3.5.4.1, download 3.5.4.1 once yourself: that copy can't update.
- With more than one AMD card, it picks the separate card with the most memory. Use `--card` to choose another.
- docs/AMD.md explains the script and what to send when you report a problem. It also linked to AMD's newest instructions, which install ROCm 10.2. SUS-WRF needs ROCm 7, so it now links to 7.2.4.

### Known limits

- The AMD script has not been tried on a real AMD card, only with simulated ones.
- Keep the domain still has not been tested with HRRR data.

# 3.5.4 | Landmarks, saved setups and safer hosting

### Chase mode

- The detailed map shows its landmarks. There are 1,011 of them, such as the Devon tower and the State Capitol in Oklahoma City, and you can't drive through them. They were in the download before, but a broken data file kept every one from loading.

### Main page

- Saved setups keep every setting. Hurricane mode, surface lows, terrain, sounding pockets, the speed target, real-time chase, the auto tornado zoom, run ahead, GPU usage and chase recording used to be lost. Setups saved with an older version don't have them: set them again and save.
- The rain map shows real amounts in mm, at the pointer and in the legend. It used to show the logarithm, so 50 mm read as about 5.7 mm.
- With the map centre in the Southern Hemisphere, the numbers under the sounding (helicity, STP, SCP and storm motion) now match the ones the run uses.
- CIN shows a dash when a sounding has no buoyant layer. The Blizzard sounding used to show about -20,900 J/kg.

### Safety

- Another website open in your browser can no longer send commands to SUS-WRF, such as stopping a run or deleting a setup.
- One player sending broken data can no longer disconnect the other players, freeze their game or empty the host's map.
- A setup file someone sends you can no longer run code in the page.
- A radar's name in a setup file can no longer choose the folder its files are saved in. Names are up to 8 letters and digits.
- A website can no longer make SUS-WRF contact another PC by asking for a file there. Library folders you added on a network drive still work.

### AMD graphics cards (experimental)

- On Linux or WSL2 with ROCm, SUS-WRF now picks ArWen's own AMD mode. Before, ArWen refused to start. This has not been tested on a real AMD card. On Windows, a PC with only an AMD card still runs the model on the processor.
- docs/AMD.md is a new setup guide. Its install steps have not been tried yet.

### Known limits

- The landmarks were checked at two places in Oklahoma City. Their effect on the frame rate has not been measured.
- Multiplayer between two PCs has not been tested with this version.

# 3.5.3 | Faster chase mode in heavy rain

### Chase mode

- Clouds and rain take less work to draw. On an RTX 4070 Ti, a frame takes about 20 % less graphics card time inside heavy rain and close to a tornado. The picture looks the same. Storms far away cost the same as before.
- **Temporal clouds when slow** is a new setting under Quality, on by default. If Temporal clouds are off and the graphics card stays too slow for 5 seconds, even at the lowest dynamic resolution, they switch on at Balanced until you leave the page. A message tells you when it happens. Set it to Off to stop this.
- Falling hailstones are now off by default, also for players who had them on. Turn them on with the Hail setting. You still hear hail hit the car.
- Dynamic resolution no longer drops because of a graphics card timer that reads too high, as one Mac's did.
- The bug report now names Apple graphics cards. It also lists the size the picture is really drawn at, the frame time, the raindrops drawn and the distance to the nearest tornado.

### Model

- More microphysics schemes to pick from: Thompson with 2-moment graupel and hail, more versions of P3, and Jensen-ISHMAEL. Setup downloads the Jensen-ISHMAEL tables too, so the tables are now about 800 MB.
- Every grid size takes two more acoustic steps per time step.
- ArWen is updated to 3.1.2. Setup now installs netCDF4 itself, which ERA5 weather needs and ArWen no longer brings.

### Known limits

- The speed was measured on Windows with an NVIDIA card. It has not been tested on a Mac yet.
- In a browser without a graphics card timer, a slow processor or a 30 Hz screen can also switch Temporal clouds on.

# 3.5.2 | Wildfires, snow and a folding setup panel

Snow and fire each have their own tab. Both are still being tested, and they stay off unless you turn them on.

### Wildfires

- Fires spread with the formula WRF-Fire uses (Rothermel, with Anderson's 13 fuels), so fuel, wind, slope and moisture all matter. The fuel comes from the land cover, or you can pick one of the 13 for the whole map.
- The fire feeds its heat and water vapor into the model's air. The updraft and any pyrocumulus come from the model itself, and no cloud is drawn in.
- Embers can start new fires ahead of the front. You can switch them off.
- The model's 3-D wind carries the smoke, and chase mode draws it as volumetric smoke.
- Flames in chase mode are volumetric too. A small gas simulation on the graphics card makes them rise, tear and flicker, and they bend with the wind. The front creeps unevenly through the fuel, patches keep burning behind it, and the ground is left black with glowing embers.
- Trees catch fire if the flames reach high enough, and end up as black trunks. Taller trees only get scorched. Grass and crops burn down to stubble.
- The **Pyrocumulus** button sets up a whole run: a 500 m grid, a 64 km domain and seven fires in a line in dormant brush. There is also a fire-weather setup, on a 500 m grid.
- **Crown fire** is a switch, off by default, and WRF-Fire doesn't have it. In conifers or mixed woods, a hot enough surface fire climbs into the treetops. With enough wind it then runs from crown to crown several times as fast, with taller flames and more heat, smoke and embers. The **Crown fire** button sets up a run in the Black Hills of South Dakota.
- The Fire tab shows the burnt area, head speed, flame length, fuel moisture, heat release in GW and how many fires the embers have lit.

### Snow

- Lake-effect snow and blizzards. The map can show visibility and snow on the ground, and chase mode has snowy roads and whiteouts.

### Main page

- The setup panel folds down to a slim strip of icons, so the map gets bigger. To fold it, click the open tab or the button at the top, or press Ctrl+B. Click any icon to open it again. It also folds when you launch a run, and your browser remembers how you left it.
- While the panel is folded and nothing is running, a small card on the map shows your next run and the **Launch run** button.
- Guide and About no longer drop off the bottom of a low window.

### Known limits

- This is for looking and learning, not a forecast. Never use it to decide anything about a real fire or storm.
- Fires won't match WRF-Fire number for number. The spread rate around the front and the way heat is spread upward are different.
- The land cover is only a rough guide to the fuel, not a real fuel map.
- Nobody fights the fires, and roads and rivers narrower than about 30 m don't stop them.
- A fire that reaches about 60 km in one direction stops growing in every direction.
- How many embers fly, how far they go and how often they catch are tuned numbers, not a published model.
- Crown fire uses typical stands of trees, not surveyed ones. How long crowns burn and when their embers count are tuned too. Broadleaf woods don't crown.
- The trees in chase mode come from its own map, so they may not match the forest the model burns. With crown fire off, burning trees are only drawn and don't change the spread.
- The flames are one small simulated patch, repeated and scaled to the model's flame height. They don't push the model's air, but the fire's heat does. Where fuels are mixed, near and distant flames can differ in height.
- The main page's map shows the burnt ground and the flames, but not the smoke.

# 3.5.1.1 | 3.5.1a: internet link fix

A small fix on 3.5.1. The updater reads only numbers, so 3.5.1a is numbered 3.5.1.1.

- Chase mode's internet link no longer fails with "certificate verify failed: certificate has expired" on PCs where Windows still has an expired copy of a root certificate. The app's other downloads (maps, roads, buildings, weather data) get the same fix. Certificates are still checked.

# 3.5.1 | Automatic updates

SUS-WRF now updates itself when it starts.

### Automatic updates

- `Atmos-WRF.cmd` and `Chase-Test.cmd` check GitHub for a newer release and install it before the app opens. The download is about 60 MB.
- Saved runs, setups, config, imported soundings and ERA5 files are kept. Changes made to the app's own files are not: the replaced version stays in `.update\previous` until the next update.
- Offline, or if the update fails, the version you have starts as usual. An interrupted update is undone at the next start.
- To switch updates off, set the environment variable `ARHTMODELVIEWER_NO_UPDATE` to `1`.
- Version 3.5 and older can't update themselves: download this version once and extract it to a new folder.

### Main page

- The map toolbar moved into the header: a menu of 13 fields with each field's heights beside it, the basemap and Layers. The color scale runs along the top of the map and opens the color tables. The tools are icons down the right side.
- The lowest-level wind map can show storm-relative wind (the menu beside the color table). Ground-relative is still the default.
- Dragging no longer selects text on the main page, in chase mode or in Skew-T Lab.
- The app's name in the pages is now SUS-WRF. The launcher is still `Atmos-WRF.cmd`.

### Known issues

- Automatic updates have not been tested with other antivirus programs or on other PCs.

# 3.5 | One look for the main page, chase mode and Skew-T Lab

The three pages were redesigned to look like one program. Every setting, page and key is still there. The chase graphics and shaders are unchanged; one change to the model's WENO option is listed below.

### Look

- Plain dark grey surfaces, one blue, line icons and a new hook-echo mark. The gradients, glows and blur are gone. The main page keeps its light and dark themes.
- No page loads fonts from the internet any more.
- Main page: the map toolbar takes two rows and about half the height it had in a 1440-wide window.
- Chase menu: settings are plain rows with their whole description showing. Full screen, Radar product and minimap Size show their key.
- Skew-T Lab: matches the other two, its top bar fits on one row in a 1440-wide window, and the hodograph tools and key numbers take less room. The sounding math is unchanged.

### Chase mode

- Storm data draws its radar only when something on it changed (about one redraw every two seconds while parked, from about three a second). The Multiplayer page is no longer rebuilt every few seconds, so it does not lose the button you are on.
- The frame rate is about the same as before (RTX 4070 Ti).

### Model

- With WENO for moisture and scalars on (Physics tab, off by default), scalars other than moisture use the plain WENO scheme, not the positive-definite one.

### Known issues

- Not tested: the new pages during a real model run, multiplayer between two PCs, and AMD, Intel or other NVIDIA cards.
- The radar menu on the main page has nothing picked when the page first opens, as before.
- The loop maker, survey, tropics and METAR tools still use text symbols for some buttons.

# 3.4.13 | Codebase, Dynamics Update

- Updated code to utilize ArWen 3.1.1
- Changed vertical advection to 5th order for momentum, scalar variables.
- WENO for moisture and scalars is optional (Physics tab, off by default): with it on, 1 km test storms died out much too soon.
- Time off-centering coefficient in the vertically implicit acoustic solver now has a slight forward-in-time bias.
- Fixed running without an NVIDIA card (processor mode): it crashed on the first model step, in 3.4.12 too.
- Fixed tornadoes pulsing in chase mode: with the vortex core on, the funnel slowly got thinner and jumped wide again about every 18 s. Its width now stays the same as the fine grid follows the tornado. With the core on, funnels look somewhat wider than before.
- Fixed the clouds round a tornado drawing in and then springing back out in chase mode, every 9 to 18 s depending on the grid. The distant sky kept taking the nearby sky's turn to update. Nearby sky updates now come evenly.
- Fixed fine grids sometimes losing the cloud along a whole side.
- Clouds and rain no longer jump when the fine grids move or are swapped. They fade over.
- Lightning: a flash hidden in the cloud no longer ends in one frame, and a far flash no longer switches off the glow of a near one.
- New maps: Okubo-Weiss (deformation squared minus vorticity squared, in s⁻²) at the lowest level, 1, 3 and 5 km, the lowest value in 0–1 and 0–3 km, and a swath of the lowest value of the run. Blue is where rotation wins, yellow and red where deformation does. They only show the model's wind: they are not a tornado detector and change nothing in the simulation. See docs/Okubo-Weiss.md.

# 3.4.12 | Placed storms start again when the graphics card is full

A fix for a bug report: storms could not be added once the run had started. The report had no log, so this is the likely cause, not a confirmed one. The model's physics and the chase graphics are unchanged.

### Placing storms during a run

- With the chase page open on this PC, a storm you place may use the "maximum" GPU share (86 % of the card) if that memory is really free. Since 3.4.6 opening the page cut the limit to 72 %, and a run already holding more than that could start no new storm. Automatic storms keep the lower limit. This applies with the GPU setting on maximum, the default.
- If the card is really full, a placed storm waits for up to an hour of model time and is tried again every minute. It then starts with its whole push. Before, the push ran out while it waited, and a warm bubble was lost at once.
- The map says why a placed storm is waiting or was refused, and marks it "waiting for GPU memory". Before, only the log said so, right after saying that the storm had started.
- A run holding more than its limit can still move its patches with their storms, as long as they do not grow.

### Known issues

- Not tested: chase mode open on a real 12 GB card that is full (a smaller card was simulated), and what a placed storm's extra memory does to the chase frame rate.
- In a fixed domain, a storm too far from the others is still refused. The map is meant to say so now; that message was not tried in the page.
- A run over its limit can fill the log with "would exceed the GPU budget" lines, as before.

# 3.4.11 | Rounder tornadoes, a faster first start, real debris, bug reports

### Tornadoes and clouds

- Funnels are shaded by the tornado zoom's own cloud, so they look round instead of like flat grey cut-outs. No light is added: what the open side gains, the other side loses.
- Funnels and the cloud around them carry fine texture that turns with the vortex, at the speed of the model's own wind. It depends on model time alone, so every player and every replay seek shows the same thing. It fades out where nothing rotates.
- When a tornado zoom appears, the ragged cloud base fades over instead of turning smooth in one frame. The jump is less than half of what it was; a small step remains.

### Debris

- Pieces close to the camera have real shapes: splintered boards, bent and torn sheet metal, bricks, forked branches, leafy clumps. They were plain boxes and flat rectangles. How debris moves, and how much there is, has not changed.

### Start

- The first start with Balanced clouds takes about 20 s instead of 33 s on the test PC. One large shader was being compiled twice.
- The first start with clouds Off takes about 21 s instead of 17 s, because of the new funnel shading.
- The start panel counts the shaders as they finish. The count stands still for most of the wait, and the page may too.

### Bug reports

- Chase menu, bottom: "Bug report" makes one file with a picture of the view, your graphics card, your settings, the model time and recent page errors. It is shown to you first and saved on your PC. Nothing is uploaded.
- Chat, player names, addresses, join links, tokens and folder names are left out, and so are players' own car decals.

### Model speed

- This is the first zip with the model speed work of 24 December, listed under 3.4.10 below: a test storm went from about 86 to 149 times real time (RTX 4070 Ti, i7-13700K, one 1 km storm).

### Cost (RTX 4070 Ti, 1280 x 720, average of ten scenes, against 3.4.10)

- GPU time per frame: Off 4.6 % more, Balanced 3.1 % more.
- Worst scenes: a close tornado with Off 18 % more, a partly formed funnel 10 % more, a wall cloud 8 to 9 % more.
- Close debris adds about 0.1 to 0.15 ms a frame near a tornado.

### Known issues

- The new funnel look was judged on made-up test tornadoes. In the few saved real storms tried (a wall cloud, a partly formed funnel, a touchdown) it changes little. Some saved history has no wind in it, and there the turning texture does not appear.
- Storm bases are still smooth and dark. A texture for them was built and left out: it drew stripes in thin bases. It is in the code, switched off (BASE_TEX in render.js).
- Debris changes from the simple to the detailed shape at once, at about 20 pixels long.
- Debris ground height is sampled every 500 m, so beside a pit or steep dip small pieces can sink into the ground.
- Four browser session tests (replay, multiplayer, page life, endurance) lost their test browser when run back to back on one browser profile, which 3.4.10 did not. Each passes with its own profile. The cause was not found.
- The 4-minute endurance run ended with a cloud history acceptance of 0 (0.98 in 3.4.10). Its last picture check was fine. Not explained yet.
- Not tested: a full live chase with a real tornado, multiplayer between two PCs, AMD, Intel and other NVIDIA cards, 1080p and higher for the new parts, long sessions, a tornado zoom leaving the picture.

# 3.4.10 | Volumetric cloud overhaul, probe readings, power flashes on the big map

The clouds are drawn from the same model data as before. What changed is how that data becomes a picture. Tables, techniques and rejected ideas: `docs/Clouds-3.4.10.md`. Pictures: `docs/Clouds-3.4.10-gallery.html`.

### Clouds: shape

- Cloud detail no longer deletes thin cloud. 3.4.9 cut away most cloud under about 0.3 g/kg and left small round puffs the model does not have. The new detail moves water around within a cell and keeps its mean, so anvils and thin decks are drawn where the model has them.
- Three sizes of lumps instead of two weak ones, with firm billowing edges on growing towers. Detail fades out where the grid is fine enough to carry its own (100 to 250 m), so tornado zooms show the model's cloud alone.
- Thinner air aloft now makes cloud thinner too, in the picture, its shadows and the far cloud.
- The detail depends on model time alone. Two pages at the same moment show the same cloud, whichever weather they saw first. In 3.4.9 that could differ by up to 112 of 255 brightness levels; now by at most 4 in the tests.

### Clouds: light

- Clouds shade themselves over short distances, so towers show their lumps in the sun.
- Light from the sky reaches bases and anvil undersides from all sides instead of straight down only.
- Moonlit and unlit night storms can be read as storms. They were black shapes.
- A lightning flash at night shows the tower's form instead of turning it white. This is a display choice, like an eye adapting.
- The Relief slider sets how strongly the lumps are lit: 0 is smooth, 0.6 the default.

### Clouds: drawing

- With temporal clouds Off, the dots along cloud edges are down by about two thirds against 3.4.9 (average of 43 test scenes).
- The ray steps are short where they show and long deep inside, and each ray looks for the edge of the cloud it enters.
- Grain in backlit storms is gone. It was a last 1 % of light that was cut off unevenly.
- Off: a flash no longer glows on for several frames, and a fast turn no longer draws a double picture.
- Balanced and the other temporal modes: tornado zooms and their cloud glide with the vortex between weather updates, and fewer wrong dashes show on the horizon.

### Speed (RTX 4070 Ti, 1280 x 720, average of ten scenes)

- GPU time per frame: Off 18 % lower, Balanced 13 % lower than 3.4.9. At 2560 x 1440: 20 % and 18 % lower.
- In a live run with a young, small storm the GPU time did not change. The savings come from views full of cloud.
- Balanced now saves less against Off than it did, because Off gained more.
- Not every view is faster. Looking up at a base costs 4 % more in Off, 11 to 14 % more in the uncapped test. A whole supercell costs about 6 % more in Balanced at 1080p and 15 % more in Performance.
- First start with temporal clouds on: 38 s instead of 43 s on the test PC. First start with Off: unchanged, about 21 s.
- Graphics memory: 0.5 MB more. Model speed with the chase view open: no measurable change.

### Model speed (RTX 4070 Ti, i7-13700K, one 1 km storm)

- The radar and map frame work below took a test storm from about 86 to 117 times real time, with the same storm, radar output and map frames, bit for bit.
- Radar: clutter, storm sampling, low-level rotation, noise and Level II encoding take far fewer trips to the GPU. Clutter is about 7 times faster per sweep, sampling 8, noise 4. The rotation check is about 25 times faster.
- Map frames and the 3-D view's history are packed in the background. Each one held the model up for about 55 ms, now 8 ms. A frame can reach the page a fraction of a second later than before.
- On CPUs with fast and slow cores the model's main thread now stays on the fast ones. On the slow ones the test storm ran at half speed. Set `ARHT_ANY_CORES=1` to turn this off.
- The model no longer stops four times a step to read its physics safety checks. It reads them every 3 steps or sooner. The storm is the same, bit for bit, and the test storm ran about 10 % faster (120 to 132 times real time). Every check still runs and a run that goes bad still stops, up to 3 steps later than before. Nests are still checked at once.
- The steady environment's correction (taken from the reference column) no longer waits for the GPU twice a step and uses fewer, larger GPU jobs. The test storm ran about 4 % faster, the same bit for bit.
- The model core no longer works out three things each step that the app never uses: running energy totals, a record of settled cloud water, and eclipse dimming when no eclipse is near. With an eclipse within 10 days of the model's time the dimming stays on.
- Python's full memory cleanup runs only when there is something to clean up, and the storm swaths use fewer trips to the GPU. With the line above, the test storm ran about 8 % faster (138 to 149 times real time), the same storm, maps and radar pictures.
- The model core's hail size estimate (HAILCAST) is off. Nothing in the app showed it and it does not affect the storm. A mature storm ran about 12 % faster without it in one test.
- Not tested: the CPU version, hurricane mode, radar over terrain, a storm with a strong tornado, and other PCs. Grids other than 1 km were not timed.

### Probes and map

- A small box at the top left shows each probe's wind speed and pressure while probes are out. It follows your units and dims when nothing new has come in for 10 seconds. The test tornado sends no pressure, so it shows a dash there.
- Power flashes of the last minute now show on the big map (G) as they do on the minimap.

### Known issues

- Funnels and wall clouds are still smooth and evenly grey. Finer grids do not yet add visible detail.
- Cloud bases are darker than in 3.4.9 and still short of texture. A storm base at sunset is nearly black.
- A tower can be hard to find against a bright overcast. That ice cloud is in the model; 3.4.9 left it out.
- With clouds Off the hardest cloud edges can show small two-pixel steps. Balanced does not have them.
- A base can look ragged before a tornado zoom appears and smooth after it.
- A daytime flash still whitens the whole storm. Faint blue patches can show in rain at the edge of a zoom.
- Short dashes can still show on the horizon over raised ground with temporal clouds on.
- The crystal and droplet sizes used for brightness are typical values, not taken from the model.

Not tested: a full live chase with a real tornado, two PCs in multiplayer, real rope, wedge, twin or rain-wrapped tornadoes (scripted ones only), probe box and map flashes in multiplayer, hours-long sessions, and other graphics cards.

Unchanged: atmospheric physics, microphysics, model and nest resolution, vehicle physics, multiplayer messages, the fallback path and WebGL2 support. Off is still the default.

# 3.4.9 | Tornado sirens, shared lightning, new debris, replay bookmarks

### Replay bookmarks

- The replay bar marks each tornado's touchdown, peak and end. Hover a marker for its details, click it to go there. Insert / Delete (or the buttons) go to the previous / next one, 5 s of model time before the event. Works with recordings already made.
- Power flashes are marked once you have seen them in a replay: the page makes them by chance, so a recording does not hold their times. Kept in this browser.
- A paused replay now stops the storm too, and a seek cuts straight to the new time. Before, the storm ran on after a pause and glided through a seek, ending up to 44 s off in a test.
- The replay's messages ("Replay at 2x") now show on the screen. The replay keys give way to a key you have bound to driving.

### Lightning

- Anvil crawlers: branching lightning that spreads along the underside of the model's anvil for a second or two, its light going with the tip.
- Cloud-to-cloud bolts beside the storm. Cloud in front of a channel hides it.
- New setting, Lightning and power -> Cloud-to-cloud lightning: Glow only (as 3.4.8), Normal (default), Frequent. The total flash rate is still the model's.
- All bolts are drawn without notches at their bends.
- Multiplayer: everyone sees the same flashes, at the same place and moment. The host draws them; each player's own lightning setting still applies. The test drive keeps its own flashes on each page.

### Tornado sirens

- Towns of 200 people or more have siren stations about a mile apart, more of them in bigger towns. They sound while a tornado warning covers them, 3 of every 5 minutes of storm time.
- The nearest is the loudest. The others are quieter and duller with distance, carry farther downwind and are gone past about 7 km.
- Each is a pole with a turning horn and a mark on the minimap, red while it sounds, the same for all players. New setting: Sound and alerts -> Warnings -> Tornado sirens.

### Debris

- Up to 12,000 small pieces (shingles, boards, sheets, branches, leaves, clods) now fly on the graphics card, in the same wind as the tornado's dust, each with its own weight and drag. No measurable change in GPU time, and less processor time close to a tornado (RTX 4070 Ti, 1280 x 720).
- Debris rises into the funnel instead of lying in a flat ring round its foot: light pieces go high, heavy ones stay low. A weak tornado lifts less.
- Fixed: debris taken out of the air after about 2 s in violent tornadoes; debris over 2.5 km away moving in jerks; pale dust blobs drifting straight through the circulation; pieces popping in and out.
- Where the graphics card cannot do this, debris is made the old way.

### Multiplayer

- A friend's first click on Join no longer says "No run".
- Friends now get the town list, which the sirens and town lights use.

### Temporal clouds (still Off by default)

- Power flashes now light the cloud and the funnel with temporal clouds on. They did not before.
- Fewer and shorter wrong lines on the horizon, and less light left over after a flash at night.
- No needless history resets with Dynamic resolution off.
- Tested against Off: close funnels (0.5 to 4 km), two tornadoes, rain curtains, night, lightning, multiplayer on one PC, replays from 0.1x to 60x, 60 mode switches and one 9-minute run. In the test scenes Balanced used 29 % less GPU time than Off on average (RTX 4070 Ti, 1280 x 720).

Known issues: with temporal clouds on, short dashes can still show on the horizon in fast pans under a low sun and for a frame in lightning; in a low-sun drive the horizon row can be slightly too bright; a faint 1 px rim can show round the car. The first start with temporal clouds on takes longer while the shaders compile (about 50 s against 24 s with Off in a fresh browser on the test PC; under 1 s after that). In multiplayer, other players' pages can notice a short replay seek late.

Known issue in multiplayer: for a few seconds after the host seeks a replay, pages can show different flashes. Sirens can start or stop up to about 4 s apart between players.

Not tested: bookmarks, sirens and debris on a recording with a real tornado; sirens, debris and the new lightning in a full live model run; how the sirens sound to a listener (only their levels were measured); multiplayer between two PCs; debris with two tornadoes at once; sessions over 9 minutes; other GPUs; Quality and Ultra Quality.

Unchanged: atmospheric physics, nest and tornado resolution, vehicle physics, how players' cars are shared. The host and friends need the same version for shared lightning.

# 3.4.8 | Chase Mode visual update

See [technical notes, benchmarks and remaining issues](docs/Chase-visuals.md) and the [Discord summary](docs/Discord-3.4.8.txt).

### Cloud volumes

- Snapshots are blended as linear water content (g/kg) instead of log-encoded values. The old blend thinned moving funnels halfway between updates.
- Blends are advected along the resolved 3-D wind from both snapshots, with rotation estimated from low-level vorticity. Interrupted blends restart from the volume on screen.
- Nests cross-fade when added, removed or resized. The fine-detail region glides when a nest recentres instead of jumping in one frame.
- The display resampler uses shape-based (signed distance) interpolation between model levels, reducing stair-stepped funnels. Display only.

### Ray marching

- Empty-space skipping: each volume stores clear distances in 4-voxel blocks, covering both blend endpoints, all nests and procedural detail.
- Tornado dust: the ray segment before the first sample is now integrated, and steps are limited to about 0.2 optical depth. This removes the dotted ground inside a tornado.
- Leading-edge samples no longer count dust twice (white speckling).
- Funnels are self-shadowed from their own nest data. Relief shading uses a centred difference along the sun direction, on direct light only.

### Temporal clouds

- Reprojection uses each pixel's own ground distance, fixing horizon flashes under a low sun.
- Lightning changes are taken up at once by pixels with weak samples, fixing the dark horizon line.

### Debris and precipitation

- Debris is seeded around the circulation, moved by the finest resolved wind with per-type drag, and stepped by full elapsed model time. The 100 ms frame cap is gone.
- Rain and snow share one wrapping volume. Camera cuts clear stale motion.

### Gameplay

- Field probes (keys 2 and 3, Shift+2 for CSV): up to 6, sampling model wind, gust, temperature, dew point and pressure at 1 Hz, each with a camera. Local to the player.
- On-foot lofting no longer counts landing fall speed as updraft.

### GPU time per frame

RTX 4070 Ti, 1280 x 720, native clouds (Off), original 3.4.8 to this update:

- Whole storm: 2.71 to 2.43 ms (-10%)
- Ultra zoom, 4 km: 4.17 to 2.55 ms (-39%)
- Mature tornado, 4 km: 4.25 to 4.12 ms (-3%)
- Mature tornado, 1.5 km: 4.38 to 4.98 ms (+14%)

Measured before the last three visual fixes. The Balanced results and more scenes are in the technical notes.

Unchanged: atmospheric physics, nest and tornado resolution, vehicle physics, multiplayer protocol.

Known issues: replays, the live tornado view, CPU-only runs and some rain edges still look stepped. The lowest funnel can be lost in low sun glare. Balanced can show short horizon dashes in fast pans.

Outside the Chase web code, `volume.py` holds the display resampler, and `server.py` and `runahead.py` answer the probes' air requests (`/api/c/air?probes=1`).

## Original 3.4.8 release notes before the visual update

The shader comparisons and performance results below describe the original build only.

- New setting, Display -> Quality -> Temporal clouds: Off (as 3.4.7), Performance, Balanced, Quality, Ultra Quality and Automatic. The volumetric clouds are marched at a lower internal resolution with a different sub-pixel offset each frame and rebuilt at full resolution from the previous frames. The history follows the camera and the clouds' own wind-driven motion, and is rejected or weakened where the image cannot be trusted (newly revealed areas, rotating tornado cores, fast changes). Off is the default; Balanced is the suggested mode once on.
- The ground, roads, cars, trees, buildings, debris, rain, lightning, power flashes, stars and the HUD stay at full resolution every frame and never enter the cloud history. Cloud lighting, tone mapping and the storm look are the 3.4.7 code. Off draws the 3.4.7 picture with the 3.4.7 shader.
- Cloud resolution setting (Match mode or 50-100 %), cloud diagnostics on the HUD and seven debug views (depth, motion, valid and rejected history, confidence, current frame, reconstructed) for testing.
- Local simulation priority can lower the cloud resolution while the model needs the GPU (not in Graphics Priority). Atmospheric physics, nest and tornado resolution, vehicle physics and multiplayer are unchanged.
- History resets on teleports, camera and view changes, volume recentres, replay seeks, resizes and stalls. If the GPU cannot run the temporal path, or a temporal frame fails, Chase draws the 3.4.7 pass.
- First use: the temporal shaders compile once per browser. With a temporal mode saved, the first page load took about 15 s longer on the test PC (later loads under 1 s). Switching it on during a session gives one pause of about 16 s the first time.
- Measured on an RTX 4070 Ti, 1280 x 720, live model with an Ultra three-nest tornado zoom: Automatic priority, GPU time per frame 2.98 ms with Off, 2.46 ms Balanced (-17 %), 2.11 ms Performance (-29 %); model speed retained 84 % Off, 88 % Balanced and Performance. At 1920 x 1080: 5.96 ms Off, 4.17 ms Balanced (-30 %); retained 71 % Off, 80 % Balanced. Simulation Priority (30 FPS, 75 % render scale): no GPU gain; retained 92 % Off, 93-94 % with temporal. Frame rate stayed at the priority caps (45 and 30 FPS) in every case. Images: SSIM 0.996 or higher against Off in still, yaw, zoom, drive and teleport tests.
- Not yet tested: a close tornado funnel, night and lightning, multiplayer driving with it on, long sessions, other GPUs. See docs/Temporal-clouds.md.

## Discord update

SUSWRF 3.4.8 adds Temporal clouds to Chase Mode (Display, Quality). It is off by default. Turned on, the storm clouds are drawn at a lower resolution and rebuilt over several frames, while the road, cars, rain and lightning stay sharp. On the test PC with an Ultra tornado zoom, Balanced cut GPU time per frame by 17 % at 1280 x 720 and 30 % at 1920 x 1080, and the model kept 88 % and 80 % of its speed (84 % and 71 % with it off). Frame rate stays at the priority cap. The first time you turn it on, the browser compiles its shaders, so expect one pause or a slower first load. Close tornado, night and lightning views are still untested, so please report anything odd, with the Cloud debug view if you can.

# 3.4.7 | Chase performance test build

- Local simulation priority offers Automatic, Simulation Priority, Balanced and Graphics Priority. The first two respond to measured model speed and temporarily reduce rendering load when a nest starts.
- Matching sky requests share a worker. On supported GPU runs the server copies cloud and wind fields while the model is locked, then samples and compresses them outside the lock.
- Real-time chase skips redundant sky recording when the model has no lead. When ahead, it spaces out cloud recording and limits pending work.
- Distant weather and dust update less often under load. Hidden tabs suspend nonessential scenery streaming. The performance display includes weather timing when available.
- Includes the 3.4.6 cloud and debris changes. See docs/Chase-performance.md for measured results and outstanding tests.

- Automatic now caps rendering at 45 FPS and 85% scale with three or more nests or a tornado zoom at 60 m or finer. The short Ultra test retained 80.8% of model speed compared with 69.7% before this adjustment.

## Discord update

SUSWRF 3.4.7 is ready for testing. Chase Mode now adjusts graphics and weather updates when your local simulation falls behind. Matching weather requests share one build, and real-time mode skips unnecessary cloud updates. Try Simulation Priority if a tornado zoom slows down your run. In a short three-nest GPU test, Automatic retained 81% of model speed and Simulation Priority retained 92%. Full driving and long-session testing are still pending.

# 3.4.6 | Chase visuals

- Replaced the diagonal cloud sampling pattern, refined cloud edges and softened fine sky noise with Experimental graphics on.
- Low cloud uses more of the deck's diffuse lighting. Dust no longer counts as rain for storm tint.
- Tornado effects follow the displayed volume time where track data is available. Airborne debris moves with its vortex until ejected or grounded.
- Auto host profile limits local rendering to 30 fps and at most 66% scale below 0.85x live speed. It releases the extra limits at 0.98x. Replays, test drives, remote players and deliberate sub-real-time speed limits are excluded.

# 3.4.6 | Maximum GPU usage

- The run can now use much more of the graphics card. Before, it held itself to 72 % of the card's memory (75 % of what was free) at all times. Now, while chase mode is closed, it may use up to 86 % (88 % of what is free): on a 12 GB card that is up to about 10.3 GB instead of 8.6 GB. Bigger storm patches and tornado zooms fit before the memory budget says no, and zooms move on the card instead of through system memory.
- Chase mode on this PC switches it back to balanced. While your own chase page is open and visible, the run goes back to the 3.4.5 limits so the 3-D view keeps room on the card. About 15 s after you leave chase mode (or hide its tab), it goes back to maximum. Friends' chase pages run on their own GPUs and do not count.
- Going back to balanced stops the patches and zooms from growing and hands CuPy's spare memory back to the card at once. Grids already on the card keep their memory until they shrink or go.
- Setting: Domain tab, Run speed: "Maximum GPU usage (balanced while chase mode is open)", on by default. Untick it to stay balanced all the time, as in 3.4.5. It can be changed during a run. The Log notes each switch, with the budget and how many GB the run may use.
- Not past 86 %: Windows starts moving a program's memory out to shared system RAM before the card is completely full, and the model then runs up to 100x slower.
- Checked: on a 12 GB card, a run started at maximum (16.8 M cells); with the chase page reported open it dropped to balanced (13.8 M cells, 8.6 GB) within a poll; 20 s after the page went away it was back to maximum (10.3 GB); unticking the setting held it at balanced. Not checked: frame rates or model speed with a full storm at maximum.

# 3.4.5 | Chase replays

- Record a run for chase mode, then drive it afterwards at any speed. On the Chase tab, tick "Record the next run for chase replay" and launch. The run is never held to real time (real-time chase, the speed target and the speed cap are switched off for it), so it can use a finer grid and the finest tornado zoom: it simply takes longer. The auto tornado zoom is switched on with it unless you untick it.
- While it runs, every grid (patches and nests) is saved every 30 s of model time (10-60 s): the cloud with its funnel, the rain and hail, the 3-D wind, the ground, and the air at the ground for the car. The tornado zoom's grids are saved every 5 s (2-10 s) while one is running, so the tornado moves smoothly. The storm state, warnings, tornado tracks, lightning and the map's radar frames are kept too. Everything goes into the run's folder, under chase/. A 1 km run with one storm took about 100 MB for two hours.
- Once the run has stopped, the Chase tab lists the recordings. "Load and chase" opens chase mode on one, with no model running. A REPLAY bar at the bottom shows the run's clock: play and pause (End), back or forward a minute (Home, Shift+Home), a seek bar, and the speed from 0.1x to 60x (PgUp, PgDn), with an option to loop. The car always drives in real time; only the storm's clock changes. Chase mode's own run-speed menu also changes the replay's speed.
- Between two saves, the cloud and the wind at the car are blended point by point, so the storm evolves smoothly rather than jumping every 30 s. The tornado zoom comes from the nearest of its own 5 s saves.
- Multiplayer works as before: friends see the replay at the host's speed. Only the host changes it.
- Not in a replay: damage on the ground, the 3-D view's other fields (reflectivity, vorticity), the tornado view's live volume, and METAR stations.
- Checked: on a 1 km run with one storm, recording kept up with the model (45 saves and 8 MB in the first 45 s), and a run with a tornado zoom at medium detail saved its 167 m and 333 m grids every 5 s. In chase mode the replay loaded, the storm, the radar map and the warnings showed, the speed and pause keys worked, and a cloud volume answered in about 0.3 s. Not checked: the auto zoom catching a tornado on its own (neither test storm made one), the ultra detail and its disk size, and the frame rate, because another program was using the GPU.

# 3.4.4 | Tornado zoom: picking and moving

- See where a click puts the zoom before you click. With the Tornado zoom tool, the solid box under the cursor shows the spot: the low-level rotation nearest the cursor, or else the storm's low-level mesocyclone. The click sends that exact spot, so the zoom lands where it was shown. Shift-click puts it exactly under the cursor.
- Pick the storm you click on. Snapping now favours the rotation nearest the click and then centres on that rotation's own peak. Before, a click could jump up to 12 km to a stronger rotation on another storm.
- Drag a running zoom to move it. With the Tornado zoom or Move tool, drag its box; otherwise drag the circle at its centre. The zoom's nest levels are moved and keep what they resolved where the old and new boxes overlap. Nothing is rebuilt, so the move takes one model step. A moved zoom stays where you put it for 2 model minutes and does not jump back to the strongest rotation nearby. An auto zoom you move becomes yours.
- Click again with the same detail, box and core: the zoom moves instead of being torn down and rebuilt.
- The box appears on the map as soon as you click or drop it, and the map refreshes right away instead of waiting for the next poll.
- Checked: the new rotation search gives the same results as the old one; in a synthetic test, a click 2 km from one vortex no longer jumps 8.5 km to a stronger one. On a live GPU run, the preview answered in 80-260 ms (2.5 s the first time), a new zoom appeared 2.3 s after the click, and a 2.8 km drag moved the zoom in one step. Not checked: long timings, because another run was using the GPU at the same time.

# 3.4.4 | Stop Run, map loading and layout

- Stop Run acknowledges cancellation immediately after confirmation. The model exits at a safe checkpoint. Launch remains disabled until cleanup finishes.
- Keep Pause and Stop in the header. Wrap tornado controls, scroll long zoom lists and keep settings inside the map. Show all four setup buttons in two rows.
- Load independent startup data in parallel, reuse unchanged maps and cache compressed map responses.

# 3.4.4 | ERA5 and Chase loading fixes

- Added local ERA5 NetCDF input, UTC range checks, clearer archive errors and a limit on retained weather hours. See era5-input/README.txt.
- Discard outdated weather previews when the date changes.
- Skip temporal blending on blank targets, keep the visible canvas stable during dynamic scaling with bloom, and validate weather packets before uploads.

# SUSWRF 3.4.4 (on top of 3.4.3)

**Rain colours by how much rain there is.** Light rain and the thin shafts round the rear-flank downdraft are now grey, moderate rain turns a slate blue, and only a heavy rain and hail core goes green. Before, any shaft that was mostly rain under thick cloud took the full green and the full blue together, which read as flat teal, worst in the RFD. The blue has less green in it, and the ground's light under rain follows the same grading. Storm tint still sets how strong all of it is.

**Faster ground pictures.** The satellite or map picture under the chase view is made several times faster and sent several times smaller: a JPEG where the picture is fully covered (PNG only where there are gaps), each map tile's pixels found once instead of scanning the whole picture per tile, and the last 16 pictures kept so a reload, a second player nearby or the map toggled back gets them at once. A 1024 px ground went from 1.3 s and 1.9 MB to 0.23 s and 0.3 MB (1 ms when repeated); a 2048 px one from 5.2 s and 7 MB to 0.84 s and 1.1 MB.

**The page's files are kept by the browser.** Scripts, the landmarks and the car models were sent in full on every visit. Now the browser keeps them and asks each time whether they changed, so a reload gets "not modified" for all of them, while an update still reaches it at once. Text files (scripts, landmarks) are also compressed: the 3 MB of landmarks goes as 0.7 MB. This matters most for friends joining over the tunnel.

**A smoother start.** The water's ripple texture is made from tables instead of 5.5 million sines (190 ms to 25 ms, the same picture to the bit), and the ground textures' average colours use a lookup table and are skipped for the normal maps (two stalls of ~75 ms gone). In the test drive the stalls after pressing Go add up to about 470 ms instead of about 900 ms.

Checked: in the test drive (the rain before and after at the same moment, the start measured with the browser's frame timing), the water texture compared byte for byte with the old one, the ground pictures and file caching timed against the server, and the bundled Node tests. Once running, the test drive holds about 6 ms a frame (99 % under 12 ms), so frame spikes while driving were not found there; how the weather boxes of a real run behave over the tunnel has not been measured yet. Still slow at the start: the first frame (~140 ms, the shaders being built), the road data (40-80 ms) and the terrain (~60 ms).

