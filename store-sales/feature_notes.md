# Store Sales feature notes

Decisions and why, numbered, for [plan.md](plan.md). Task: forecast 16 days of sales for 1,782 series (54 stores × 33 families). Scored by RMSLE.

## Decisions

### 1. Validation copies the test setup

The test is the 16 consecutive days right after the training data ends, for all 1,782 series. So each validation fold is 16 consecutive days of all series, trained only on the days before it. Several windows rather than one, for two reasons. First, they cover more situations (holidays, promotions, oil moves). Second, they measure noise, so a gain between two models can be told apart from luck, fold by fold. The number of windows and their spacing are decided at step 2.
