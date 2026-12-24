## dev, seeds [0]: 270 rows, 88 episodes, 43 scenes; 253 rows with a past-only GT velocity

| Prediction | all | 1-2 s | 2-4 s | >= 4 s |
|---|---|---|---|---|
| rows | 270 | 131 | 81 | 58 |
| (a) filter p, filter v: ADE / signed along-error | 7.30 / -4.68 | 2.82 / -1.34 | 6.75 / -3.85 | 18.16 / -13.40 |
| (b) filter p, GT v: ADE / signed along-error | 4.00 / -1.22 | 1.27 / -0.43 | 3.40 / -0.37 | 10.99 / -4.21 |
| (c) GT p, GT v: ADE / signed along-error | 3.78 / -0.82 | 0.99 / -0.09 | 3.30 / +0.15 | 10.75 / -3.82 |
| (b') filter p, GT v (past only): ADE / signed along-error | 4.52 / -1.74 | 1.69 / -0.58 | 4.01 / -0.51 | 12.20 / -6.41 |
| (c') GT p, GT v (past only): ADE / signed along-error | 4.34 / -1.29 | 1.46 / -0.24 | 3.93 / +0.06 | 11.99 / -5.93 |
| (d) BeliefMem output: ADE / signed along-error | 7.56 / -5.44 | 2.95 / -1.71 | 6.90 / -4.44 | 18.88 / -15.26 |

### all rows  (X − a; seed-averaged, scene-bootstrap 95% CI; wins = seeds where a is better)

| Stratum | X | Δerr | Δal |
|---|---|---|---|
| moving vehicle | b | -3.301 [-6.786, -1.355]* (0/1) | +3.460 [+0.999, +7.638]* (1/1) |
| moving vehicle | c | -3.521 [-7.042, -1.544]* (0/1) | +3.865 [+1.438, +7.929]* (1/1) |
| moving vehicle | d | +0.260 [-0.108, +0.579] (1/1) | -0.758 [-1.050, -0.448]* (0/1) |
(b) filter p, GT v: lag 4.68 -> 1.22 m (74 % removed), ADE diff upper -1.355 -> velocity at loss is the main source

### rows with a past-only GT velocity  (X − a; seed-averaged, scene-bootstrap 95% CI; wins = seeds where a is better)

| Stratum | X | Δerr | Δal |
|---|---|---|---|
| moving vehicle | b | -1.846 [-2.607, -1.240]* (0/1) | +1.695 [+0.828, +2.791]* (1/1) |
| moving vehicle | bp | -1.409 [-2.172, -0.771]* (0/1) | +1.426 [+0.574, +2.528]* (1/1) |
| moving vehicle | cp | -1.589 [-2.380, -0.878]* (0/1) | +1.868 [+0.937, +2.974]* (1/1) |
(b) filter p, GT v: lag 3.16 -> 1.47 m (54 % removed), ADE diff upper -1.240 -> velocity at loss is the main source
(b') filter p, GT v (past only): lag 3.16 -> 1.74 m (45 % removed), ADE diff upper -0.771 -> criterion not met

| Velocity at the last detection (episodes) | seed | median error, m/s | median along-error | mean along-error | share too slow |
|---|---|---|---|---|---|
| filter, regime C (87/88 with GT speed > 0.5) | 0 | 0.99 | -0.44 | -0.53 | 0.68 |
| CenterPoint, raw (87/88 with GT speed > 0.5) | 0 | 1.61 | -1.11 | -1.20 | 0.67 |
