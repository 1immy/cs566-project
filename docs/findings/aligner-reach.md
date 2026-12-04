# Aligner search reach

Question: does the aligner's search range limit the fast end of our results?

## Reach
`src/alignment.py` matches 8x8 blocks coarse to fine over at most three pyramid levels, each half the size of the next. The search radius is `COARSE_SEARCH_RADIUS = 4` px at the coarsest level and 2 px at the two finer levels. In full-resolution pixels that is 4 x 4 + 2 x 2 + 2 = **about 22 px per axis**. Motion beyond that between a group and the reference cannot be followed exactly.

## Check
`python scripts/check_aligner_reach.py` reruns the numpy simulator (`src/synthetic.py`, the `kitchen1` 128 x 128 ground truth, seed 566, the same settings as [synthetic-sweep.md](synthetic-sweep.md)) with the shipped radius and with radius 8 (reach about 38 px). Groups of 64, last-group reference, fixed gain 2.7. PSNR in dB:

| Coarse radius | Reach (px) | Speed (px) | Aligned | TAA |
|---:|---:|---:|---:|---:|
| 4 (shipped) | 22 | 10 | 30.15 | 29.28 |
| 4 (shipped) | 22 | 20 | 27.16 | 26.55 |
| 4 (shipped) | 22 | 40 | 22.42 | 23.23 |
| 8 | 38 | 10 | 30.15 | 29.27 |
| 8 | 38 | 20 | 27.16 | 26.54 |
| 8 | 38 | 40 | 23.46 | 23.18 |

The radius-4 rows reproduce the synthetic sweep exactly.

## What it supports
- At 10 and 20 px the wider search changes nothing, so the reach does not limit those speeds.
- At 40 px the wider search raises aligned PSNR by about 1.0 dB (22.42 to 23.46).
- With the wider search TAA is behind alignment at 40 px too (23.18 against 23.46). The one simulated point where TAA was ahead is therefore most likely an effect of the search limit, not an advantage of history rejection; TAA's clamp and blend seem to absorb part of the misalignment that the shorter search leaves.

## What it does not support
One image, one seed, one burst per speed, global translation only. We did not rerun the Blender sweep or the 31 challenge bursts with the wider search; every reported result uses the shipped radius 4.
