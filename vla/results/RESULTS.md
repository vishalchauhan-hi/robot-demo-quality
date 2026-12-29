# Results on Square

Made by `vla/report.py` from `scores.jsonl`. Success over 200 trials for each model. Differences are in points.

## The same delay all through a recording

| Training data | Seed 0 | Seed 1 | Seed 2 | Mean | Lifted the nut |
|---|---|---|---|---|---|
| damaged, left in | 25.5% | 23.0% | 22.5% | 23.7% | 56.5% |
| damaged, deleted | 36.5% | 36.5% | 39.0% | 37.3% | 59.7% |
| damaged, repaired | 56.5% | 57.5% | 60.5% | 58.2% | 77.0% |
| healthy | 57.5% | 57.0% | 53.5% | 56.0% | 81.7% |

| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |
|---|---|---|---|---|---|
| repaired minus deleted | +20.0 | +21.0 | +21.5 | +20.8 | +18.9 to +22.7 |
| repaired minus left in | +31.0 | +34.5 | +38.0 | +34.5 | +25.8 to +43.2 |
| repaired minus healthy | -1.0 | +0.5 | +7.0 | +2.2 | -8.4 to +12.7 |
| deleted minus left in | +11.0 | +13.5 | +16.5 | +13.7 | +6.8 to +20.5 |

The same 200 starts, repaired against deleted:

| Seed | only the first succeeds | only the second succeeds | exact sign test |
|---|---|---|---|
| 0 | 61 | 21 | p = 1e-05 |
| 1 | 60 | 18 | p = 2e-06 |
| 2 | 67 | 24 | p = 7e-06 |

## A delay that changes during the recording

The healthy models are the ones from the first table.

| Training data | Seed 0 | Seed 1 | Seed 2 | Mean | Lifted the nut |
|---|---|---|---|---|---|
| damaged, deleted | 39.0% | 40.0% | 37.0% | 38.7% | 63.8% |
| repaired, one delay | 58.5% | 51.0% | 52.0% | 53.8% | 76.2% |
| repaired, step by step | 56.5% | 53.0% | 60.0% | 56.5% | 78.2% |
| healthy | 57.5% | 57.0% | 53.5% | 56.0% | 81.7% |

| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |
|---|---|---|---|---|---|
| step by step minus deleted | +17.5 | +13.0 | +23.0 | +17.8 | +5.4 to +30.3 |
| step by step minus one delay | -2.0 | +2.0 | +8.0 | +2.7 | -9.8 to +15.2 |
| one delay minus deleted | +19.5 | +11.0 | +15.0 | +15.2 | +4.6 to +25.7 |
| step by step minus healthy | -1.0 | -4.0 | +6.5 | +0.5 | -12.9 to +13.9 |

The same 200 starts, step by step against deleted:

| Seed | only the first succeeds | only the second succeeds | exact sign test |
|---|---|---|---|
| 0 | 63 | 28 | p = 0.0003 |
| 1 | 54 | 28 | p = 0.005 |
| 2 | 69 | 23 | p = 2e-06 |

The same 200 starts, step by step against one delay:

| Seed | only the first succeeds | only the second succeeds | exact sign test |
|---|---|---|---|
| 0 | 34 | 38 | p = 0.7 |
| 1 | 29 | 25 | p = 0.7 |
| 2 | 41 | 25 | p = 0.06 |
