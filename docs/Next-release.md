<!-- Goes to the top of CHANGELOG.md with the version number. Its first line must stay a version: update.py reads it. -->

# Not released yet | Macs, and smoother chase graphics

### Macs (experimental)

- SUS-WRF runs on Macs with Apple Silicon (M1 or newer). `Atmos-WRF-Mac.command` is a new launcher that sets it up, starts it and installs new releases. You need Python 3.13 and Apple's Command Line Tools first: see the README.
- The model runs on the Mac's GPU. The first start checks the GPU's results against the processor's. If the GPU fails, the model runs on the processor instead, which is slower. `--cpu` always uses the processor.
- Chase mode draws at 1080p on a Mac and drops to 720p if the Mac can't keep up, but not while that Mac is also running the storm. You can also pick 1440p, 1080p or 720p in **Menu > Display > Resolution**.
- The Mac setup has the HRRR decoder, and chase mode's internet link downloads Cloudflare's `cloudflared` when it is first switched on.
- On a Mac's GPU, the Physics tab shows how fast each microphysics scheme and physics suite ran a small test storm, and marks the ones that leave a part to the processor.
- All physics suites but TEMPO's work on Macs. New runs use the built-in core unless you pick one. The first start downloads the CAM radiation tables that one of them needs (20 MB).
- Thompson microphysics works on Macs. The first start makes its lookup tables, which takes about half a minute and 380 MB.
- Jensen ISHMAEL works on Macs too. The first start downloads its tables (76 MB) from WRF's repository on GitHub.
- Thompson Hail/Graupel/Aerosol works on Macs. The first run that uses it makes its tables, which takes about a minute and 675 MB.
- P3 works on Macs. TEMPO can't start on one, so the microphysics menu leaves it out there. A setup from another computer that uses it runs Milbrandt-Yau instead.
- WSM7 (only in old saved setups) can't run on a Mac's GPU: the processor runs its main part.

### Chase graphics

- **Temporal clouds** is now on Automatic for everyone who has not saved display settings. It was Off. Saved settings stay as they are.
- A new storm volume is prepared over several frames, so there is less stutter once a second.
- While you play and run a storm with a fine tornado zoom on the same computer, the picture is no longer held to 45 fps and 85% resolution if the model has at least twice the speed it needs. It still gives way as soon as the model falls behind.
- On a computer that is far too slow, quality drops faster. After a step up that did not hold, it waits longer before the next one.
- Browsers that don't report the GPU's time now lower the quality too when they are slow.
- In browsers that don't report the GPU's time (Firefox, Safari), one or two hitches no longer lower the picture's resolution, and a frame limit above the screen's own rate no longer does either.
- Once a computer has kept up again for 30 seconds, the resolution also comes back quickly after the next dip. Picking a Resolution starts it again at full detail.
- Smoke, flames, sparks and the fire's glow no longer show through a tornado, its dust, rain or cloud in front of them.
- With Temporal clouds off, storms no longer show stray white specks at cloud edges.
- The camera now zooms out to 0.7× as well as in to 8×: hold **−**, turn the wheel (with Shift outside first person), or press Shift+Z. In the driver's view, the dashboard and window posts follow the zoom.
- Pressing **G** (or the key you bound to Go somewhere) again now closes the big map without moving you.

### Sample soundings

- The default sounding, "OUN 1999-05-03 2350Z classic Plains outbreak", is **not** the real balloon from Norman on May 3, 1999. It is a made-up sounding for a day like that, and its label now says "(not real)". For the real one, get station KOUN at 1999-05-04 00 UTC in the Atmosphere tab.
- That sounding and "ARHT violent long-track tornado day" (also made up) had 1000 hPa at a ground 357 m above sea level, where the pressure is about 960 hPa. Their heights are lowered to fit and the levels below the ground are left out. The default storm is weaker than before, and the sea-level pressure warning is gone.

### Soundings from the internet

- In the Atmosphere tab, **Weather balloon or forecast (internet)** gets a real sounding by station and time: balloons from past decades, or an HRRR, RAP, GFS, RRFS or NAM forecast from the newest run or a past one (about three months back; the HRRR to 2014). It lists the stations each one has, and **Show stations on the map** marks them so you can click one. It is kept in the library under Imported.

### GR2Analyst

- **Share with other computers and Parallels**, in the Radar tab, lets GR2Analyst on another computer or in a virtual machine poll the run. Starting with `--lan` is no longer needed. They get the feeds, not the controls of your runs.
- The Radar tab's GR2Analyst section can add, switch and remove the simulated radars while a run is going.
- The station plots (`metars.txt`) now follow the radar loop with a new reading for every radar volume (they used to change every 10 minutes), show only stations inside the model's domain at that time, and are larger on high-DPI screens.
- Airport radars (TDWRs) now send dealiased velocities by default, as the WSR-88Ds do. Untick **Dealias velocity** when adding one for the raw, folded data.
- In runs faster than real time, warnings and station plots no longer jump back and forth along GR2Analyst's loop.
- Wind barbs for strong winds no longer run past the station.
- 1,749 state mesonet sites join the airports, among them the Oklahoma, West Texas and Kansas mesonets. On the map, zoom in to see them.

### Microphysics, on every system

- With a Thompson scheme, **Rain evaporation** in the Physics tab sets how fast rain evaporates, from 0 to 150% of WRF's rate. It was fixed at 60%, which is still the default.
- The microphysics menu uses the names in the WRF Users' Guide.
- Thompson Aerosol-aware (the default) and Thompson Hail/Graupel/Aerosol can start from WRF's monthly aerosols for the run's place and date, so storms form in cleaner or dirtier air as they would there. On a Mac the first start downloads the file (155 MB). Elsewhere a run uses it if it is in `runtime/home/.gpuwm/wif`, and otherwise takes the same made-up profile as before.
- Air that blows in through a domain's edges now carries aerosols. Before, it carried none, and a long run slowly lost them. NSSL's and WDM6's cloud nuclei no longer fade at the edges either.
- Storm and tornado zooms now pass on everything NSSL, P3, Jensen ISHMAEL and Thompson Hail/Graupel/Aerosol keep about their particles: numbers, volumes and shapes. Before, only part of it was passed on, and rain, graupel or hail in a zoom could get an impossible size or density.

### Radar

- With the model on the processor, the radar now uses the reflectivity of Thompson, NSSL, Milbrandt-Yau, Purdue Lin, WSM5 and WDM6 themselves. It used a rough estimate before, which made Thompson's hail cores about 13 dBZ too weak and gave NSSL's a flat 70 dBZ. P3, Morrison, Kessler, WSM3 and WSM6 weren't affected, nor were NVIDIA cards. Jensen ISHMAEL, Ferrier and WSM7 still use the estimate everywhere, because ArWen has no reflectivity for them.

### Soundings

- Loading a table with other columns than the viewer reads, such as SounderPy's CSV, now shows a warning. Its winds were wrong without a message. SounderPy's SHARPpy and CM1 files load correctly.

### Starting and stopping, on every system

- With `--lan`, GR2Analyst and the phone remote on another computer work again. Since 3.4.11 the app refused them, because it took every request from the network for one from the internet link.
- Ctrl+C in the window now gives the app up to 35 seconds to save the run. Before, it was cut off at once and could lose the last two minutes.
- A computer that wakes from sleep no longer risks having its run stopped as "not advancing".

### Known limits

- Tested on one Mac, an M5 Pro. Slower Macs were only simulated.
- These changes were not tested on Windows or Linux.

