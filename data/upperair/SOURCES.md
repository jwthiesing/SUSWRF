stations.csv: the weather balloon (RAOB) sites of Iowa State's IEM station table
(https://mesonet.agron.iastate.edu/sites/networks.php?network=RAOB), with the first and last year each has soundings
(no last year: still flying).  Fetched December 2026.
Twelve places that table has wrong are corrected from NOAA's IGRA list (igra2-station-list.txt), most of them longitudes whose decimals
were added the wrong way (Omaha -96.37 as -95.6): KAPX KFWD KILX KLIX KLKN KOAX KOTX KREV KRNK KTFX KUNR CWSE.
Ten more, mostly given at the airport, are moved to IGRA's place for the balloon launches of the same years: CWMJ K1Y7 KACY KBNA KCID KLPC
KMFL KREE KWWR MMMX.

forecasts.csv: the sites Penn State has HRRR, RAP, GFS, RRFS, NAM and NAM nest (nam4km) BUFKIT files for (https://www.meteo.psu.edu/bufkit/), one column a model.  The ids are from its
map pages, the places from the files.  Names: the METAR or balloon station of that id if it is within 25 km, else the nearest town in cities.csv.
Fetched December 31, 2026.
