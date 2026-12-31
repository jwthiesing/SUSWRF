# Okubo-Weiss maps

The Okubo-Weiss parameter (OW) compares how strongly the horizontal wind deforms the air with how strongly it turns
it. The code is in `arhtmodelviewer/okubo.py`. It only reads the model's winds; nothing in the model uses it.

## The formula

Bachman (2021), *An Eulerian Scheme for Identifying Fronts and Vortices in Quasi-Balanced Flows*, J. Phys. Oceanogr.
51(10), doi 10.1175/JPO-D-21-0037.1, equation 11: `W = s² − ω²`, with `s² = s_n² + s_s²`.

| | |
|---|---|
| Normal deformation | `Sn = ∂u/∂x − ∂v/∂y` |
| Shearing deformation | `Ss = ∂v/∂x + ∂u/∂y` |
| Vertical relative vorticity | `ζ = ∂v/∂x − ∂u/∂y` |
| Okubo-Weiss | `OW = Sn² + Ss² − ζ²` (s⁻²) |

- **OW < 0:** rotation outweighs deformation.
- **OW > 0:** deformation outweighs rotation.
- **OW ≈ 0:** they balance, or both are weak.

Not divided by 4, no Coriolis, no smoothing, no scaling. The code works out `Sn² + 4 (∂v/∂x)(∂u/∂y)`, which is the same
thing without subtracting two large squares.

What it adds to vorticity: straight-line shear, such as a gust front's, can have as much vorticity as a mesocyclone,
but its deformation is just as large, so its OW is about 0. Only air that really goes round has OW well under 0.

## What it cannot tell you

- **Not a tornado detector.** A negative value says rotation wins at that place, on that grid, at that moment. It does
  not show a tornado, how strong one is, or whether the vortex lasts or keeps hold of its air.
- **It does not show the direction of rotation.** Cyclonic and anticyclonic vortices of the same strength give the
  same value. Use the vorticity map for the direction.
- **It assumes gradients that change slowly along the air's path.** The paper notes (its footnote 1, after Basdevant and
  Philipovitch 1994) that this generally holds only in vortex cores. Outside them, read OW as a comparison of two rates,
  not as a forecast of how the air will be stretched.
- **It comes from two-dimensional, incompressible flow.** Storms are neither. Uniform convergence cancels out of OW, so an
  updraft's strong inflow neither adds nor hides anything: use the convergence map with it. With convergence, the sign
  of OW still tells whether the horizontal velocity gradient turns the air, but not whether air is drawn in or thrown
  out.
- **It sees horizontal gradients of the horizontal wind only.** Vertical shear and tilting are left out, which the paper
  gives as the main weakness of OW at fronts. A horizontal vortex (a roll, a gust front's head) does not show as
  rotation.
- **It depends on the grid spacing.** It is made of squared differences: the same storm gives about −10⁻⁵ s⁻² on a 1 km
  grid and values hundreds to thousands of times larger on a grid of tens of metres. Compare values only at the same
  spacing. The pointer shows the spacing.

## The maps

| Product | Shows |
|---|---|
| `ow` | OW at the lowest model level, the level of the vorticity map |
| `ow01`, `ow03` | The lowest OW of any level with its centre in the lowest 1 or 3 km, each level worked out on its own |
| `ow1km`, `ow3km`, `ow5km` | OW of the wind interpolated (linearly in height) to 1, 3 and 5 km above ground |
| `owtrack` | The lowest lowest-level OW each place has had since the run began |

**Derivatives.** The C-grid winds are averaged to the cell centres and differenced over two cells, one-sided in the
outermost row, exactly as the vorticity map does. All four derivatives use the same centred winds. The C-grid's own
`∂u/∂x` spans one cell only; mixed with the cross derivatives it would answer differently to a vortex a few cells wide
and show deformation that is not there. So OW's normal deformation is not built from the same differences as the
convergence map.

**Levels.** Derivatives are taken along the model's levels, as the vorticity map's are. Over steep ground the slope's
part of a horizontal derivative is missing.

**Nests.** Each grid uses its own winds and spacing. No derivative crosses from one grid to another. The outer 6 cells of a
nest are not shown (the grid outside it is): the wind there is blended toward the outer grid's, and on a 56 m zoom that
gave values about 100 times the zoom's own, gone 6 cells in. When a zoom moves, the seam of its old edge can stay in its
wind for a while and shows as thin straight lines of deformation. The lines are in the model's wind, not added by the map.

## The swath

- Every grid keeps a running minimum on the card, as 32-bit numbers, after each of its own steps (each sub-step for nests).
- The minimum goes onto tiles fixed to the ground when a map frame is made, and when a grid moves, is resized or is
  removed. A moving nest's past stays where it happened.
- The outer 6 cells of each grid are left out: that is its boundary zone and the difference across it.
- Each spacing has its own layer of tiles; they are never merged. The map shows the lowest value any grid had at a
  place, and the pointer says which spacing it came from. A grid leaves out the ground under a finer one while that one
  is there, so a nest's track is drawn with the nest's own cells. So a tornado zoom's part of a track looks stronger than the
  same track on the coarse grid.
- If the watchdog takes the run back to a checkpoint, what was added since then is dropped.
- Grids finer than 10 m are drawn at 10 m or a little coarser, the lowest of the cells in each pixel.
- It is not a tornado track or a damage track.

## Codes and colours

Map products are 8-bit. OW covers too many powers of ten for evenly spaced codes, so these carry its inverse
hyperbolic sine:

```
code = asinh(OW / 1e-6) * k + 128        k = 127 / asinh(10 / 1e-6)        0 = no data
OW   = 1e-6 * sinh((code - 128) / k)
```

- The sign and an exact zero (code 128) are kept. The range is ±10 s⁻².
- The error is under 7 % of the value (or 7·10⁻⁸ s⁻² near zero), which is why the pointer shows two digits.
- The packet's header has `"asinh": 1e-6` for these products only. All others are packed as before.

The colours are the same two ramps in every table: blue, violet and white for rotation, yellow, red and maroon for
deformation, nothing drawn near zero. The tables differ only in where they begin and end:

| Table | From | To |
|---|---|---|
| Default | 10⁻⁶ | 1 |
| Environmental | 2·10⁻⁷ | 10⁻⁴ |
| Supercell | 10⁻⁶ | 10⁻² |
| Tornado | 10⁻⁴ | 1 |
| Custom range | four powers of ten under the end | yours |

They are fixed: nothing is rescaled from frame to frame or from grid to grid. None of the values is a tornado threshold.

## Tests

- `tests/test_okubo_weiss.py`: flows with a known answer at 1000 to 10 m, a Rankine vortex, a separate float64 NumPy
  version, and processor mode against the GPU.
- `tests/test_okubo_weiss_encoding.py` and `tests/okubo_weiss.cjs`: the codes, the page's decoding and colours, and the
  cells left out at a nest's edge.
- `tests/test_okubo_weiss_swath.py`: moving, resized and removed nests, rollbacks, invalid winds, mixed spacings.

## Checked on a storm

One storm (the "ARHT violent long-track tornado day" sounding, 1 km grid, Ultra tornado zoom at 56 m), 51 min into the
run. A short-lived vortex with about 20 m/s of wind at the lowest level, not a mature violent tornado. Same frame, same
view:

| Reflectivity | Vorticity |
|---|---|
| ![Composite reflectivity](okubo-weiss/reflectivity.jpg) | ![Lowest-level vorticity](okubo-weiss/vorticity.jpg) |
| **Okubo-Weiss (Tornado colours)** | **Surface convergence** |
| ![Okubo-Weiss](okubo-weiss/okubo-weiss.jpg) | ![Surface convergence](okubo-weiss/convergence.jpg) |
| **Minimum Okubo-Weiss swath** | |
| ![Minimum Okubo-Weiss swath](okubo-weiss/minimum-swath.jpg) | |

- The lowest OW (−0.13 s⁻²) is one cell from the highest vorticity. The vorticity map's codes end at 0.254 s⁻¹, so it is at
  its limit there and OW is not.
- The bands of vorticity spiralling into the vortex are red or yellow in OW: shear, not separate vortices.
- The straight yellow line on the left is the zoom's edge. These pictures were made before the outer 6 cells were left out.

A second storm (the 3 May 1999 Oklahoma sounding, same grids, 65 min) never got a strong vortex: at most about 14 m/s at the
tracked spot. Its lowest OW on the 56 m grid was still about −10⁻² s⁻², from small eddies that came and went. So values
like that do not mean a tornado.
