# Results on Square

Made by `vla/report.py` from `scores.jsonl`. Success over 200 trials for each model. Differences are in points.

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

| Seed | only repaired succeeds | only deleted succeeds | exact sign test |
|---|---|---|---|
| 0 | 61 | 21 | p = 1e-05 |
| 1 | 60 | 18 | p = 2e-06 |
| 2 | 67 | 24 | p = 7e-06 |
