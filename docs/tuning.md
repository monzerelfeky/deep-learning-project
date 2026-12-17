# Hyperparameter tuning (spec 5.8)

Grid Search, Random Search and Optuna on Scratch CNN V3, and a smaller Grid and Random Search on ResNet18.

**In short:**

- With the same number of trials, **Optuna's settings scored highest in repeated short runs** on Scratch CNN V3, narrowly ahead of
  Grid and Random Search. It also took the least time (53 minutes, against 59 and 57).
- **The learning rate matters most.**
- **The current settings stay.** In a full run, the tuned settings learn faster but end at the same accuracy (65.9% against 65.7%). On
  ResNet18 no method found reliably better settings.

## In simple terms

A model learns its weights by itself, but some settings have to be chosen before training starts, such as how big each
learning step is. These are the **hyperparameters**. Tuning means training the model several times with different
settings and keeping the ones that score best on the validation photos.

| Method | How it picks settings | Good at | Weak at |
|---|---|---|---|
| **Grid search** | Tries every combination from a short list | Easy to explain, covers the list completely | Tries only the listed values, and the number of trials grows fast |
| **Random search** | Picks each value freely inside a range | Every trial tests a new value of every setting | Can miss a good area by chance |
| **Optuna** | Starts randomly, then picks values close to those that worked. Stops bad trials early | Spends less time on bad settings | Needs many trials before its guesses get good |

| Setting | What it does |
|---|---|
| Learning rate | Size of each learning step. Too small is slow, too large is unstable |
| Weight decay | Keeps the weights small, which makes it harder to memorize the training photos |
| Mixup/CutMix share | How often two training photos are blended together, which also works against memorizing |

## What was wrong with the first version

The first search (`configs/tuning.yaml`, results in `outputs/comparison/`) used Scratch CNN V2.

| Problem | Evidence |
|---|---|
| Time taken was not recorded, although the spec lists it | No time column in `outputs/results/` |
| Random search could not find anything new | It drew from the same short list as the grid, so all 4 random trials repeat grid trials |
| The difference between the methods was within luck | The same settings scored 0.8 to 3.7 points lower when random search ran them again. The methods differed by 1.9 to 2.5 points |
| Unequal budgets | 12 grid trials, 4 random trials |

ResNet18 also had 10 trials before (`outputs/resnet_tuning/`). Their settings were chosen by hand, so that was neither a
grid nor a random search, and it used an earlier training recipe.

## How the new search works

| | Scratch CNN V3 | ResNet18 (enhanced recipe) |
|---|---|---|
| Config | `configs/tuning_v3.yaml` | `configs/tuning_resnet18.yaml` |
| Trials | Grid 8, Random 8, Optuna 8 | Grid 6, Random 6 |
| One trial | 25 epochs (full run: 200) | 20 epochs at 224 px (full run: up to 50 at 384 px) |
| Learning rate | 0.02 to 0.12 | 0.5 to 4 times the rates in use, for all six layer groups |
| Weight decay | 0.0001 to 0.001 | 0.0001 to 0.01 |
| Mixup/CutMix share | 0.2 to 0.8 | not tuned |

**A fair comparison:** on each model, every method gets the same number of trials, the same ranges, the same number of
epochs, the same seed and the same type of GPU (Kaggle T4). Time is measured for each trial.

**Choices that matter:**

- **Short runs use a shortened schedule.** The full V3 run warms up for 5 epochs and turns Mixup off for the last 10. In 25
  epochs that would be more than half of the training, so the short runs use 2 and 1.
- **Optuna starts guessing after 4 trials.** By default its first 10 trials are random, so 8 trials would have been plain
  random search.
- **Optuna can stop a trial from epoch 12 on**, and only once 4 trials have finished. A trial stops if its best score so far is
  below the median of the finished trials at the same epoch.
- **ResNet18 trials stop at epoch 20.** The recipe unfreezes the network in stages. The best epoch of the full run was 19, while
  only the last two stages of the network and the classifier were training.

**Luck is measured.** The same settings give a different score with a different random seed, and the winner of a search is
partly the luckiest trial. So the best settings of each method, and the settings used now, are trained again with three new
seeds (43, 44, 45). Only these repeats count when the methods are compared.

**Rules, fixed before the runs:**

1. All decisions use the validation set. No tuning run scores the test set.
2. Two methods differ only if the averages of their repeats are further apart than 2 × pooled standard deviation × √(2/3).
   Otherwise there is no clear winner.
3. The V3 settings with the highest repeat average get one full 200-epoch run, unless they are the settings used now.
4. They replace the settings used now only if that run is at least 5 points better in validation accuracy **and** the paired
   95% interval excludes zero. Only then is the test set scored, once.

## Results: Scratch CNN V3

| | Grid search | Random search | Optuna | Settings used now |
|---|---|---|---|---|
| Trials | 8 | 8 | 8 (1 stopped early) | 1 |
| Best macro-F1 in the search | **0.130** | 0.119 | 0.128 | 0.086 |
| Found in trial | 5 | 3 | 7 | - |
| Total time | 58.8 min | 56.9 min | **53.1 min** | 7.7 min |
| **Average of 3 repeats** (macro-F1) | 0.113 ± 0.009 | 0.111 ± 0.007 | **0.128 ± 0.011** | 0.080 ± 0.004 |
| Average of 3 repeats (accuracy) | 13.9% | 13.5% | **15.2%** | 9.8% |
| Best learning rate | 0.08 | 0.099 | 0.115 | 0.05 |
| Best weight decay | 0.0002 | 0.00012 | 0.00021 | 0.0005 |
| Best Mixup/CutMix share | 0.3 | 0.45 | 0.52 | 0.6 |

The scores are low because a trial trains for only 25 epochs. They are for comparing settings, not for judging the model.

![Best score so far, by trial and by time](../outputs/tuning_v3/search_progress.png)

![Repeats with new seeds](../outputs/tuning_v3/repeats.png)

By our rule, a difference counts if it is larger than 0.0128.

- **All three methods found better settings than the ones used now**, for a short run: +0.031 to +0.048.
- **Optuna's settings scored highest in the repeats, but narrowly.** They lead grid search by 0.0147 and random search by 0.0173.
  A stricter test that accounts for comparing many pairs (Tukey) would not count either lead (p = 0.18 and 0.10). It agrees
  that all three methods beat the settings used now (p ≤ 0.006).
- **Grid and random search are tied** (0.0026 apart).
- **Repeating mattered.** Judged by the search alone, grid search would have won with 0.130. In the repeats the same settings
  averaged 0.113, so that trial was partly lucky.
- **Optuna was the fastest** because it stopped trial 8 after 12 of 25 epochs. That saved about 4 minutes. Grid and random search
  trained equally long (200 epochs). Their 2-minute gap comes from the machine: grid search ran in another Kaggle job.
- **Optuna's three best trials were 5, 6 and 7**, the first three after its random start.
- **Grid search's jump at trial 5 comes from the order of our list.** Trials 1 to 4 all use the lower learning rate, 0.03.

### Which setting matters most?

![Effect of each setting](../outputs/tuning_v3/settings_effect.png)

**The learning rate.** Over the 23 finished trials, its rank correlation with the score is 0.86 (1 would mean that a higher
learning rate always scores better). For the Mixup/CutMix share it is -0.44: less blending helps a short run. Weight decay shows
no clear trend (-0.08).

This also explains much of the ranking. Grid search could not go above 0.08, the highest value on its list, while random search
found 0.099 and Optuna 0.115. That is close to the upper limit of the range (0.12), so an even higher rate might score better in a
short run.

### Does stopping early throw away good trials?

Grid and random search ran every trial to the end, so we can check. Optuna's rule would have stopped 1 of the 8 grid trials and
4 of the 8 random trials, and kept the best one both times. It does make mistakes: the grid trial it would have stopped came 4th,
and random trials that came 3rd and 4th would also have been stopped.

## Do the tuned settings win a full run?

Optuna's settings had the highest repeat average, so they got one full 200-epoch run, with everything else and the seed as in the
current full run.

| Full run, validation set | Current settings | Tuned settings |
|---|---|---|
| Accuracy | 65.7% (393 of 598 photos) | 65.9% (394 of 598) |
| Macro-F1 | 0.650 | 0.648 |
| Best epoch | 177 | 198 |

**No, it is a tie.** The gap is 0.2 points, with a 95% interval of -2.7 to +3.0. The tuned model alone is right on 39 photos, the
current one alone on 38. Our rule asks for at least 5 points, so the current settings stay, the test set was not scored again, and
67.98% remains the test result of the scratch CNN.

![Both settings over a full run](../outputs/tuning_v3/full_run.png)

The chart and the numbers below use the smoothed copy of the weights (EMA, `ema_val_accuracy` in `history.csv`). Both runs' best
models come from it.

**Why tuning won the short runs but not the long one:** the tuned settings learn faster, they don't end up better. Their lead
peaks at 16.6 points at epoch 41 and then shrinks: 1.4 points on average over epochs 101 to 150, and 0.3 over the last 50. A
25-epoch trial sees only the fast part.

**What is still useful:** with the tuned settings, the model reaches 60% accuracy at epoch 71 instead of 94. That helps when training
time is short. Finding better settings for a full run would probably need much longer trials: the tuned settings were still 3 points
ahead over epochs 76 to 100, although both end level.

The two runs used different GPUs (RTX 3060 and Kaggle T4) and loading workers (6 and 4), and there is one run of each, so small
differences mean nothing. Files: `outputs/training/scratch_v3_tuned/` (its `config.yaml` still says `run_name: scratch_v3_final`,
because the new name was given on the command line).

## Results: ResNet18

| | Grid search | Random search | Settings used now |
|---|---|---|---|
| Trials | 6 | 6 | 1 |
| Best macro-F1 in the search | **0.728** | 0.726 | 0.712 |
| Found in trial | 3 | 1 | - |
| Total time | 46.1 min | 46.4 min | 7.8 min |
| **Average of 3 repeats** (macro-F1) | 0.717 ± 0.005 | **0.724 ± 0.011** | 0.718 ± 0.004 |
| Average of 3 repeats (accuracy) | 72.7% | **73.2%** | 72.4% |
| Best learning rate, times the current one | 1.5 | 1.89 | 1 |
| Best weight decay | 0.0003 | 0.00011 | 0.001 |

![Repeats with new seeds](../outputs/tuning_resnet18/repeats.png)

**There is no clear winner.** The largest gap between two averages is 0.0064, and a difference counts from 0.0125. Tuning
found nothing that is reliably better, so the settings used now stay. We did not plan a full run for ResNet18: to count as a win it would need
about 83.4% validation accuracy, more than our ensemble with human-drawn boxes reaches (80.8%).

ResNet18 is also less sensitive than the scratch CNN: its 12 search trials lie between 0.702 and 0.728, while the scratch CNN's
23 finished trials lie between 0.067 and 0.130. A likely reason is that ResNet18 starts from weights trained on ImageNet.

## What this does not show

- **Which method is better in general.** Each method ran one search per model. Another seed could change the order.
- **That Optuna learned much.** Only 4 of its 8 trials were guided.
- **The best settings for a full run.** Short runs favor settings that learn fast, such as a higher learning rate and weaker
  regularization, as the full run shows.

## Run it

```bash
python -m src.training.tune --config configs/tuning_v3.yaml --strategy current          # settings used now
python -m src.training.tune --config configs/tuning_v3.yaml --strategy grid             # or random, optuna
python -m src.training.tune --config configs/tuning_v3.yaml --strategy grid --repeat-best
python -m src.training.compare_tuning --config configs/tuning_v3.yaml                   # tables and figures

python -m src.training.tune --config configs/tuning_v3.yaml --strategy optuna --smoke   # quick check, about a minute on a GPU
```

A search stops with an error if its results already exist, so saved results are never overwritten. Move them first to run it
again. `scripts/kaggle_tune.py` runs everything on Kaggle.
