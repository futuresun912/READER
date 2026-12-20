# READER benchmarks

These runs compare the original and revised Algorithm 2 under the same linear classifier. They also measure how much validation-based feature selection and classifier calibration add. [Fold-level results](benchmark_folds.csv) include the feature count, overlap with the original subset, selected settings and both F1 scores.

## Prediction

Each cell gives **Macro-F1 / Micro-F1** averaged over five outer folds. Each fold uses labels for 30% of its training groups and keeps 60% of the original columns.

| Method | Enron | Scene | Corel5k |
| --- | ---: | ---: | ---: |
| [Published Table 2](https://www.jstage.jst.go.jp/article/transinf/E100.D/10/E100.D_2017EDP7184/_pdf#page=6), historical reference | .167 / .508 | .665 / .657 | .032 / .145 |
| Original ranking + fixed BR | .1406 / .4935 | .6456 / .6381 | .0289 / .1346 |
| Revised ranking + fixed BR | .1410 / .4951 | .6470 / .6396 | .0289 / .1346 |
| Two-step ridge configuration + fixed BR | .1410 / .5010 | .6382 / .6319 | .0302 / .1431 |
| Selected ranking + fixed BR | .1430 / .4999 | .6439 / .6365 | .0302 / .1448 |
| Full model, fixed search | .1684 / .5543 | .7062 / .6980 | .0271 / .2469 |
| Selected ranking + fixed BR, five extra trials | .1420 / .4992 | .6376 / .6316 | .0294 / .1440 |
| Full model, five extra trials | .1627 / .5466 | .6885 / .6821 | .0295 / .2447 |

The full fixed search improved Micro-F1 on all 15 folds relative to the original ranking with the same default classifier. Macro-F1 rose in all five Enron and Scene folds and two of five Corel5k folds. **Corel5k lost 0.0018 mean Macro-F1** while gaining 0.1123 Micro-F1. For equal weight per label, check the fixed-classifier results before adopting calibration.

Most of the improvement came from the classifier and decision rule. The selected ranking alone improved both averages on Enron and Corel5k and slightly lowered both on Scene. Extra Optuna trials raised Corel5k Macro-F1 relative to the fixed search but lowered all three Micro-F1 averages. These are descriptive results from one five-fold partition.

The paper reports the best results from a different parameter search. The release lacks the original fold IDs, labeled subsets and winning settings for each evaluation. The paired comparison here uses a common native SVM and grouped splits. The paper numbers provide context only.

## Protocol

1. Group identical feature rows before splitting. Shuffle groups using seed 2017 and assign them round-robin to five folds. For fold `i`, sample the labeled groups with seed `2017+i`. The remaining training groups supply unlabeled examples. Keep all test examples out of training, including graph construction.
2. Within the labeled budget, set aside one quarter of the groups for validation. Build the graphs on the inner training set, excluding validation rows. Select a ranking by the mean of validation Macro-F1 and Micro-F1 after calibrating the default classifier. Choose the first maximum throughout.
3. Hold those columns fixed while comparing seven SVM configurations. Fit each transformation on training rows only. Refit the winning ranking, transformation and SVM on all available training data. Apply the frozen decision rule to held-out examples.
4. For each label, divide twice the number of true positives by the sum of predicted and actual positives. A zero denominator contributes zero. Macro-F1 averages over all labels. Micro-F1 pools the counts before division. Average each metric across folds.

### Controls and search space

- `original` runs [d678c9b](https://github.com/futuresun912/READER/tree/d678c9ba9c021d58a8dc588bd615e5c0a4599e63). `current` uses the revised ranking. Both use the release settings α = 1, β = 0.1, γ = 10, p = 5, k = 0.1, a random start, maxIt = 100 and epsIt = 0.001. `ridge` also changes k to 0.5 and caps updates at two. This comparison combines three changes.
- `selected_br` and `tuned` use identical refitted columns. All controls through `selected_br` use raw features, binary relevance with squared-hinge linear SVMs, C = 1, regularized unit bias, no class weighting and threshold zero. `tuned` applies the selected classifier and decision rule. The CSV lists shared controls only once.
- The fixed ranking candidates in order are random (k = 0.1, 8 updates), ridge (k = 0.5, 2 and 8 updates) and lasso (k = 0.5, 2 updates). The two ridge candidates share a trajectory. This costs 18 ranking updates before refitting. Ridge and approximate lasso regress the leading centered label components on the labeled features.
- Optional Optuna TPE trials sample α, β and γ independently from powers of ten between 0.001 and 100, k from 0.1, 0.3, 0.5, 0.7 and 0.9, one of the three starts and 2, 4 or 8 updates. The first three extra trials are random. Python receives only a seed and validation scores from the extra trials.
- The seven classifier settings (transform, C, class weight exponent) are raw/1/0, raw/0.01/0, unit/1/0, TF-IDF/1/0.5, unit/4/0.5, standardized/1 per retained feature/0 and raw/0.1/0.75. Inverse-frequency weights are normalized to mean one. Each setting tests a common cutoff of 0, −0.1 through −0.8, 0.1 and 0.2, first allowing empty predictions and then filling them with the highest-scoring label seen positive in training.

## Efficiency

[benchmark_speed.m](benchmark_speed.m) measures graph construction and ten Algorithm 2 updates, excluding data loading, search and SVMs. These are median seconds across nine runs per implementation (three invocations with three timed repeats each) after warm-up, using seed 2027, 80% of rows for training and 30% of training rows labeled. The original loop needs maxIt = 11 for ten updates. Overlap is the fraction of retained columns shared at 60%.

| Data | Original | Revised | Speedup | Overlap |
| --- | ---: | ---: | ---: | ---: |
| Enron | 0.799 | 0.751 | 1.06× | 99.00% |
| Scene | 0.287 | 0.217 | 1.32× | 99.43% |
| Corel5k | 1.524 | 1.025 | 1.49× | 100.00% |

Timing depends on the machine and BLAS. Full model selection costs more than one ranking and classifier fit. Graph terms are shared across ranking candidates within the same training split. Distances are computed in blocks and the Laplacians are sparse. When β = 0 and features outnumber labeled samples, Algorithm 2 solves the smaller sample-space system.

### Implementation details

The release heat kernel uses exp(−distance²/2). Set `sigma = 1` to use the paper's width. Nearest-neighbor ties favor lower indices after excluding the sample itself. Ties and corrected stopping can change the selected subset. With γ = 0 Algorithm 2 uses the observed labels directly. With positive γ the relaxed objective admits a zero solution, so a lower objective alone need not yield a better ranking. Use training-side validation to choose an update budget.

Algorithm 1 uses the joint E-normalization of Eq. 13. The two separate constraints of Eq. 7 would be stronger. It rejects requests above the numerical rank of the constraint. The tables above evaluate Algorithm 2.

## Reproduce

Run from the repository root. The measured environment used GNU Octave 9.4 with one BLAS thread. Exact random permutations and numerical ties can differ across runtimes. The optional search used Python 3.12 and Optuna 4.5.0.

1. Keep the bundled [Enron](data/enron.mat). Download [Scene](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/scene.mat) and [Corel5k](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/corel5k.mat) into `data/` for the other rows.
2. For the original control, create a separate checkout with `git worktree add --detach ../READER-2017 d678c9ba9c021d58a8dc588bd615e5c0a4599e63`. Use a trusted directory because the benchmark executes its code.
3. Run the following commands. To use only the revised code, omit `originalFolder` and call `benchmark_speed()` for Enron.

```matlab
old = '../READER-2017';
opts = struct('originalFolder',old,'trials',0);
enron = benchmark_reader('data/enron.mat',opts);
scene = benchmark_reader('data/scene.mat',opts);
corel = benchmark_reader('data/corel5k.mat',opts);
timing = benchmark_speed(old,'data/scene.mat','data/corel5k.mat');
```

For a quick check, set `opts.fold = 1`. For the extra search rows, install `optuna==4.5.0`, set `opts.trials = 5` and repeat the five-fold calls. Each fold stores indices, scores, predictions, selected columns and validation decisions. The control fit times cover ranking only. The full model fit time includes selection and refitting.
