SUSWRF 3.4.4 | ERA5 input

Start SUS-WRF. Under Atmosphere, choose ERA5 reanalysis.
Set the date, UTC start hour and duration, then preview. Online is the default.
The last hour is inclusive. A 12 h run starting at 12Z needs 13 records through 00Z the next day.
Internet access to storage.googleapis.com is required for uncached online records.

For offline use, select Read local ERA5 NetCDF. Put both files in this era5-input folder.
Use a regular 0.25 degree latitude/longitude grid covering the weather map and its one-degree margin.
The coverage error reports the required extent. Use time or valid_time with CF time units.
pressure.nc needs z, t, q, u, v on pressure_level or level spanning 1000 to 100 hPa.
Use the full ERA5 pressure-level set where possible. Missing intermediate levels are interpolated.
surface.nc needs sp, z, t2m, d2m, u10, v10, msl. Surface geopotential can be static.
Use standard ERA5 units (geopotential in m2/s2, K, Pa, kg/kg and m/s).
Keep both files in place throughout the run. No weather data is bundled.

Checks in the installed Python environment
python -m unittest tests.test_era5
node tests/era5.cjs
