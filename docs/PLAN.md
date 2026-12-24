# Experiment plan

Written on 24 December 2026, before the main training runs. Changes made later are listed at the end.

## Question

Six people recorded the same robot task. Some were experienced and some were not. If nobody had graded them, could simple automatic checks pick the better demonstrations, and does training on those give a better robot?

## Data

robomimic multi-human sets, `Can` and `Square`: 300 successful demonstrations each, from six operators graded *better*, *okay* or *worse* (two each, 50 demonstrations per person). The grades are used only to score the checks and to build the reference conditions. They are never used to choose data in the `checks` condition.

## Part A: clumsy demonstrations

Each demonstration gets a clumsiness score: the average rank of five measures (duration, distance travelled, idle time, regrasps, shake), all weighted equally.

| Condition | Training data |
|---|---|
| all | 300 demonstrations |
| checks | the 200 with the lowest clumsiness score |
| shortest | the 200 shortest, to see if one simple measure is enough |
| random | 200 at random, to separate the effect of choosing from the effect of size |
| grades | the 200 from better and okay operators, using the human grades |

The same comparison is repeated keeping 100 (for `grades`: better operators only).

The number to keep (200 and 100) follows from the design of this dataset. In a new project it would have to be chosen by testing.

## Part B: broken recordings

30% of the 300 demonstrations get a recording fault: late actions or a stuck object reading. Compared: the damaged set, the set after the fault checks, and the damaged set with the same number removed at random. Limits for the checks come from 40 healthy demonstrations that are known to be good.

## Rules

- One policy = one data draw + one network start. Each condition has 8 seeds. Comparisons are paired by seed.
- Every policy trains for the same number of updates, whatever the size of its data.
- Model settings were chosen with all 300 demonstrations on separate tuning seeds, then fixed.
- For each policy, the best of three checkpoints is chosen on 20 validation trials. The reported number comes from 100 different test trials.
- Intervals are 95% bootstrap intervals over seeds, not over trials.
- Main comparison: `checks` against `random` and `all`, 200 demonstrations, Square. Everything else is secondary.

## Model settings

Chosen on Square with all 300 demonstrations, 2 tuning seeds and 50 trials each: predict 32 actions, carry out 16, width 1024, learning rate 3e-4, 6,000 updates. The options tried are in `results/tuning.md`. The gaps between the top options were within noise.

## Known before writing this

The link between the checks and the operator grades had already been looked at (it needs no training), and showed that duration alone separates the grades about as well as the five measures together. That is why `shortest` is included.

## Added on 25 December 2026, after the 192 planned runs

Choosing by clumsiness score did not beat random choice on Square. Looking for a reason, I compared the starting positions and angles of the chosen demonstrations. Position was the same. The score did depend a little on the starting angle of the nut, so choosing by score removes more demonstrations at some angles than at others.

One extra condition tests this on Square with the same 8 seeds: `balanced 200` ranks demonstrations inside each 45 degree group of starting angles and keeps the cleanest two thirds of every group. If lost angles were the problem, it should beat `checks 200`. This idea came from looking at the results, so it is exploratory. The outcome is reported either way.

Outcome: 62.6% against 63.4% for `checks 200` (difference -0.8 points, 95% interval -4.6 to 3.6). The idea was not supported.
