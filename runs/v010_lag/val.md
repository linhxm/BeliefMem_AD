## val, seeds [0, 1, 2]: 298 rows, 127 episodes, 57 scenes; 273 rows with a past-only GT velocity

| Prediction | all | 1-2 s | 2-4 s | >= 4 s |
|---|---|---|---|---|
| rows | 298 | 176 | 89 | 33 |
| (a) filter p, filter v: ADE / signed along-error | 4.85 / -2.99 | 2.81 / -1.35 | 5.64 / -2.92 | 13.58 / -11.93 |
| (b) filter p, GT v: ADE / signed along-error | 2.48 / -0.87 | 1.26 / -0.17 | 3.05 / -0.39 | 7.46 / -5.88 |
| (c) GT p, GT v: ADE / signed along-error | 2.08 / -0.59 | 0.89 / -0.02 | 2.69 / -0.06 | 6.82 / -5.05 |
| (b') filter p, GT v (past only): ADE / signed along-error | 2.94 / -1.56 | 1.58 / -0.52 | 3.43 / -1.44 | 8.27 / -6.84 |
| (c') GT p, GT v (past only): ADE / signed along-error | 2.55 / -1.27 | 1.27 / -0.34 | 3.00 / -1.15 | 7.60 / -6.02 |
| (d) BeliefMem output: ADE / signed along-error | 5.22 / -3.52 | 2.96 / -1.64 | 5.91 / -3.52 | 15.41 / -13.58 |

### all rows  (X − a; seed-averaged, scene-bootstrap 95% CI; wins = seeds where a is better)

| Stratum | X | Δerr | Δal |
|---|---|---|---|
| moving vehicle | b | -2.367 [-3.390, -1.397]* (0/3) | +2.118 [+0.989, +3.221]* (3/3) |
| moving vehicle | c | -2.763 [-3.831, -1.728]* (0/3) | +2.403 [+1.135, +3.639]* (3/3) |
| moving vehicle | d | +0.375 [+0.058, +0.698]* (3/3) | -0.535 [-0.809, -0.265]* (0/3) |
(b) filter p, GT v: lag 2.99 -> 0.87 m (71 % removed), ADE diff upper -1.397 -> velocity at loss is the main source

### rows with a past-only GT velocity  (X − a; seed-averaged, scene-bootstrap 95% CI; wins = seeds where a is better)

| Stratum | X | Δerr | Δal |
|---|---|---|---|
| moving vehicle | b | -2.265 [-3.197, -1.423]* (0/3) | +1.939 [+0.878, +3.028]* (3/3) |
| moving vehicle | bp | -1.790 [-2.674, -0.992]* (0/3) | +1.463 [+0.582, +2.369]* (3/3) |
| moving vehicle | cp | -2.183 [-3.080, -1.342]* (0/3) | +1.753 [+0.705, +2.777]* (3/3) |
(b) filter p, GT v: lag 3.02 -> 1.08 m (64 % removed), ADE diff upper -1.423 -> velocity at loss is the main source
(b') filter p, GT v (past only): lag 3.02 -> 1.56 m (48 % removed), ADE diff upper -0.992 -> criterion not met

| Velocity at the last detection (episodes) | seed | median error, m/s | median along-error | mean along-error | share too slow |
|---|---|---|---|---|---|
| filter, regime C (120/127 with GT speed > 0.5) | 0 | 0.89 | -0.42 | -0.67 | 0.65 |
| CenterPoint, raw (120/127 with GT speed > 0.5) | 0 | 1.32 | -0.66 | -1.03 | 0.63 |
| filter, regime C (120/127 with GT speed > 0.5) | 1 | 0.90 | -0.48 | -0.68 | 0.65 |
| CenterPoint, raw (120/127 with GT speed > 0.5) | 1 | 1.32 | -0.66 | -1.03 | 0.63 |
| filter, regime C (120/127 with GT speed > 0.5) | 2 | 0.89 | -0.47 | -0.66 | 0.66 |
| CenterPoint, raw (120/127 with GT speed > 0.5) | 2 | 1.32 | -0.66 | -1.03 | 0.63 |
