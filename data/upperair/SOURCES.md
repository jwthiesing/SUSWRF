stations.csv: the weather balloon (RAOB) sites of Iowa State's IEM station table
(https://mesonet.agron.iastate.edu/sites/networks.php?network=RAOB), with the first and last year each has soundings
(no last year: still flying).  Fetched December 2026.

forecasts.csv: the sites Penn State has HRRR, RAP, GFS, RRFS, NAM and NAM nest (nam4km) BUFKIT files for (https://www.meteo.psu.edu/bufkit/), one column a model.  The ids are from its
map pages, the places from the files.  Names: the METAR or balloon station of that id if it is within 25 km, else the nearest town in cities.csv.
Fetched December 31, 2026.
