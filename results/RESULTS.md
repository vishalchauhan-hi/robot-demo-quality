# Results

Made by `python -m demoq.report` from `runs.jsonl`.

## Square

| Training data | Demos | Success | 95% interval | Range over seeds | Seeds |
|---|---|---|---|---|---|
| all | 300 | 70.5% | 67.0 to 73.2 | 60 to 76 | 8 |
| checks 200 | 200 | 63.4% | 59.9 to 67.2 | 55 to 74 | 8 |
| shortest 200 | 200 | 59.5% | 55.9 to 63.1 | 50 to 69 | 8 |
| random 200 | 200 | 62.8% | 58.5 to 67.1 | 52 to 72 | 8 |
| grades 200 | 200 | 71.4% | 68.1 to 74.8 | 64 to 77 | 8 |
| checks 100 | 100 | 54.9% | 52.0 to 58.6 | 49 to 66 | 8 |
| shortest 100 | 100 | 55.0% | 49.2 to 59.5 | 38 to 63 | 8 |
| random 100 | 100 | 48.9% | 44.1 to 53.5 | 37 to 59 | 8 |
| grades 100 | 100 | 63.2% | 60.4 to 66.1 | 56 to 70 | 8 |
| damaged | 300 | 64.9% | 60.5 to 68.4 | 53 to 70 | 8 |
| damaged, checked | 223 | 69.0% | 65.0 to 73.4 | 61 to 81 | 8 |
| damaged, random | 223 | 58.0% | 54.9 to 61.4 | 53 to 66 | 8 |

Paired differences in percentage points:

| Comparison | Difference | 95% interval |
|---|---|---|
| checks 200 vs random 200 | +0.6 | -2.4 to +3.8 |
| checks 200 vs all | -7.1 | -12.1 to -2.4 |
| checks 200 vs shortest 200 | +3.9 | +0.5 to +8.5 |
| checks 200 vs grades 200 | -8.0 | -13.2 to -3.5 |
| random 200 vs all | -7.8 | -12.5 to -2.9 |
| checks 100 vs random 100 | +6.0 | -0.1 to +12.6 |
| checks 100 vs all | -15.6 | -19.1 to -10.9 |
| checks 100 vs shortest 100 | -0.1 | -6.0 to +7.0 |
| checks 100 vs grades 100 | -8.4 | -12.4 to -4.1 |
| damaged vs all | -5.6 | -10.7 to -0.1 |
| damaged, checked vs damaged | +4.1 | -0.2 to +8.5 |
| damaged, checked vs damaged, random | +11.0 | +5.6 to +16.3 |
| damaged, checked vs all | -1.5 | -4.8 to +2.3 |

How failed trials ended:

| Training data | never lifted | lifted, not placed |
|---|---|---|
| all | 8.9% | 20.6% |
| checks 200 | 16.1% | 20.5% |
| shortest 200 | 18.2% | 22.2% |
| random 200 | 13.2% | 24.0% |
| grades 200 | 8.1% | 20.5% |
| checks 100 | 26.5% | 18.6% |
| shortest 100 | 21.2% | 23.8% |
| random 100 | 23.9% | 27.3% |
| grades 100 | 13.2% | 23.5% |
| damaged | 15.2% | 19.9% |
| damaged, checked | 12.0% | 19.0% |
| damaged, random | 18.6% | 23.4% |

Better against worse operators, how well each measure tells them apart:

| duration | detour | idle | regrasps | shake | all five |
|---|---|---|---|---|---|
| 0.94 | 0.93 | 0.82 | 0.60 | 0.43 | 0.95 |

Share of recordings rejected by the fault checks:

| healthy | late actions | stuck object |
|---|---|---|
| 0.0% | 100.0% | 96.8% |

## Can

| Training data | Demos | Success | 95% interval | Range over seeds | Seeds |
|---|---|---|---|---|---|
| all | 300 | 97.1% | 96.2 to 97.9 | 95 to 99 | 8 |
| checks 200 | 200 | 97.8% | 97.1 to 98.4 | 96 to 99 | 8 |
| shortest 200 | 200 | 98.2% | 97.6 to 98.9 | 97 to 100 | 8 |
| random 200 | 200 | 93.5% | 91.5 to 95.4 | 89 to 97 | 8 |
| grades 200 | 200 | 98.5% | 97.9 to 99.1 | 97 to 100 | 8 |
| checks 100 | 100 | 89.6% | 87.0 to 91.9 | 83 to 94 | 8 |
| shortest 100 | 100 | 93.2% | 91.2 to 95.0 | 88 to 97 | 8 |
| random 100 | 100 | 81.5% | 77.1 to 85.1 | 68 to 89 | 8 |
| grades 100 | 100 | 92.5% | 90.6 to 94.1 | 87 to 95 | 8 |
| damaged | 300 | 95.6% | 93.9 to 97.1 | 91 to 99 | 8 |
| damaged, checked | 223 | 95.0% | 93.0 to 97.0 | 90 to 99 | 8 |
| damaged, random | 223 | 94.0% | 92.5 to 95.2 | 90 to 96 | 8 |

Paired differences in percentage points:

| Comparison | Difference | 95% interval |
|---|---|---|
| checks 200 vs random 200 | +4.2 | +2.2 to +6.5 |
| checks 200 vs all | +0.6 | -0.4 to +1.6 |
| checks 200 vs shortest 200 | -0.5 | -1.5 to +0.4 |
| checks 200 vs grades 200 | -0.8 | -1.8 to +0.3 |
| random 200 vs all | -3.6 | -5.7 to -1.6 |
| checks 100 vs random 100 | +8.1 | +4.4 to +13.6 |
| checks 100 vs all | -7.5 | -10.1 to -5.1 |
| checks 100 vs shortest 100 | -3.6 | -7.5 to -0.2 |
| checks 100 vs grades 100 | -2.9 | -5.6 to -0.2 |
| damaged vs all | -1.5 | -3.7 to +0.4 |
| damaged, checked vs damaged | -0.6 | -2.7 to +1.8 |
| damaged, checked vs damaged, random | +1.0 | -0.9 to +2.9 |
| damaged, checked vs all | -2.1 | -4.1 to -0.1 |

How failed trials ended:

| Training data | never lifted | lifted, not placed |
|---|---|---|
| all | 1.1% | 1.8% |
| checks 200 | 1.4% | 0.9% |
| shortest 200 | 1.1% | 0.6% |
| random 200 | 3.6% | 2.9% |
| grades 200 | 0.9% | 0.6% |
| checks 100 | 5.2% | 5.1% |
| shortest 100 | 4.0% | 2.8% |
| random 100 | 9.5% | 9.0% |
| grades 100 | 2.8% | 4.8% |
| damaged | 2.8% | 1.6% |
| damaged, checked | 2.9% | 2.1% |
| damaged, random | 3.9% | 2.1% |

Better against worse operators, how well each measure tells them apart:

| duration | detour | idle | regrasps | shake | all five |
|---|---|---|---|---|---|
| 0.96 | 0.78 | 0.81 | 0.61 | 0.55 | 0.94 |

Share of recordings rejected by the fault checks:

| healthy | late actions | stuck object |
|---|---|---|
| 0.0% | 100.0% | 96.5% |

## How many trials are enough?

8 of 10 is 49% to 94%; 6 of 10 is 31% to 83%; Fisher p = 0.63. Telling 80% from 60% apart needs about 82 trials each; 80% from 75% needs 1094.
