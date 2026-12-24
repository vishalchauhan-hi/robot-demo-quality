# Settings search

All 300 demonstrations, tuning seeds 100 and 101. The two result columns are the two seeds. These runs are not used anywhere else.

First look, 25 trials per policy, width 1024, learning rate 3e-4, 6,000 updates:

| Actions predicted / carried out | Can | Square |
|---|---|---|
| 1 / 1 | 0%, 4% | 8%, 8% |
| 8 / 4 | 76%, 60% | 48%, 40% |
| 16 / 8 | 96%, 96% | 52%, 60% |

Second look, Square, 50 trials per policy:

| Actions predicted / carried out | Width | Learning rate | Updates | Square |
|---|---|---|---|---|
| 16 / 8 | 1024 | 3e-4 | 6,000 | 72%, 62% |
| 16 / 16 | 1024 | 3e-4 | 6,000 | 68%, 74% |
| 32 / 8 | 1024 | 3e-4 | 6,000 | 64%, 70% |
| **32 / 16** | **1024** | **3e-4** | **6,000** | **84%, 68%** |
| 16 / 8 | 512 | 3e-4 | 6,000 | 60%, 66% |
| 16 / 8 | 512 | 3e-4 | 15,000 | 68%, 68% |
| 16 / 8 | 512 | 1e-3 | 6,000 | 78%, 54% |

In the first look, repeated trials with the same seed did not start from exactly the same arm position. That was fixed before the second look.
