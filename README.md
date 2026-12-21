# READER

[![MATLAB and Octave checks](https://github.com/futuresun912/READER/actions/workflows/reader.yml/badge.svg?branch=master)](https://github.com/futuresun912/READER/actions/workflows/reader.yml)
[![DOI](https://img.shields.io/badge/DOI-10.1587%2Ftransinf.2017EDP7184-blue)](https://doi.org/10.1587/transinf.2017EDP7184)

**Robust Semi-Supervised Multi-Label Dimension Reduction** ranks original input columns using labeled and unlabeled training rows. Compute one ranking, choose how many columns to retain, and use them with any classifier.

[Table 2 comparison](docs/PAPER.md) · [Ridge starts](docs/RANKING.md) · [Ranking stability](docs/STABILITY.md) · [Paper claims and checks](docs/CLAIMS.md) · [Results and protocol](docs/BENCHMARKS.md) · [Fold-level data](docs/benchmark_folds.csv) · [Original release](https://github.com/futuresun912/READER/tree/d678c9ba9c021d58a8dc588bd615e5c0a4599e63)

## Quick start

Run from the repository root in MATLAB or GNU Octave. The default workflow uses the bundled Enron dataset and requires no toolboxes, Python packages or compiled extensions.

```matlab
test_READER
study = demo();  % Five folds, fixed classifier, three feature budgets
```

Core functions load their dependencies for the duration of the call. To run individual benchmarks, call [setup_READER](setup_READER.m) once per session from the project root.

```matlab
setup_READER
study = benchmark_features('data/enron.mat',1);  % One fold
```

## Select features

| Input | Shape | Contents |
| --- | --- | --- |
| `X` | n × d | Labeled training rows |
| `Y` | L × n | One row per label, encoded consistently as 0/1 or −1/+1 |
| `U` | u × d | Unlabeled training rows, or `[]` |
| `Xtest` | t × d | Held-out examples in the original column order |

Keep test examples out of both training matrices. With these inputs, use the same ranked columns for training and inference.

```matlab
[order,config] = READER_select(X,Y,U);
m = max(1,round(0.30*size(X,2)));
columns = order(1:m);
XtrainSelected = X(:,columns);
XtestSelected = Xtest(:,columns);
```

[READER_select](READER_select.m) uses Algorithm 2 with a ridge start and two updates. It returns all d indices in descending order of projection row norm. To inspect the objective and weights, call `[order,stats] = READER([X;U],X,Y,config);`. The option `k` sets the latent label width. The number of selected features is controlled by `m`.

### Optional ranking for stability

[READER_stable](READER_stable.m) combines rankings from ridge scales 0.1 and 1 with a ranking by training-column standard deviation. The two solves share both graphs. This optional step assumes comparable feature units and may favor noisy columns with high variance.

```matlab
order = READER_stable(X,Y,U);             % 50% dispersion, default for this function
balanced = READER_stable(X,Y,U,2017,.35); % Optional compromise to validate
lower = READER_stable(X,Y,U,2017,.2);     % 20% weight on dispersion
consensus = READER_stable(X,Y,U,2017,0);  % Average the two READER ranks alone
```

Use the returned order with your classifier. The defaults in `READER_select` and `READER_fit` are unchanged.

In the [primary six-dataset comparison](docs/STABILITY.md) with seed 83291, the 50% weight improved full-order Spearman correlation on all six datasets and top-60% Jaccard overlap on five. The 20% weight gave higher mean F1 scores and lower mean stability than the original preset. The table averages datasets equally and uses the same fixed classifier and 60% feature budget.

| Ranking | Jaccard | Spearman | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `READER_select` | 0.64613 | 0.57959 | 0.27434 | 0.42884 |
| `READER_stable`, 20% | 0.63224 | 0.56425 | 0.27625 | 0.43237 |
| `READER_stable`, 50% | 0.73263 | 0.76788 | 0.27089 | 0.42850 |

**When both prediction and stability matter**, try a dispersion weight of 0.35 on training splits. In a [follow-up with seed 93487](docs/STABILITY.md#follow-up-on-a-new-partition), we repartitioned the same six datasets. Relative to `READER_select` on those folds, mean Jaccard rose from 0.64362 to 0.66560 and Spearman from 0.57605 to 0.62629. Mean Macro-F1 and Micro-F1 rose from 0.27486 and 0.43081 to 0.27738 and 0.43383. Only Enron and Tmc2007 improved on all four metrics. The two experiments use different folds, so their scores cannot rank the three weights against one another.

## Fit and predict

```matlab
opts = struct('dim',0.30,'seed',2017);
[model,report] = READER_fit(X,Y,U,opts);
[pred,scores] = READER_predict(model,Xtest);
setup_READER  % Makes the evaluation functions available
f1 = Evaluation(pred,Ytest);  % [Macro-F1; Micro-F1]
```

The default fit uses the same feature order as `READER_select` with the same seed. It selects linear SVM settings and thresholds on a grouped holdout inside the labeled training budget, then refits. It needs at least two distinct labeled inputs. Save `model` for inference. Predictions and signed margins have shape L × t.

For an exact count, replace `dim` with `numFeatures`. The fractional option rounds to the nearest column, keeping at least one. After fitting, only the chosen raw columns are needed in `model.columns` order.

```matlab
model = READER_fit(X,Y,U,struct('numFeatures',m));
Z = Xtest(:,model.columns);
[pred,scores] = READER_predict(model,Z,'selected');
```

Use `opts.ridgeScale = 1` for stronger shrinkage at initialization or `opts.ridgeScale = 'auto'` to choose between 0.1 and 1 using only the inner training split and its validation groups. The default remains 0.1. See [the fixed-classifier test](docs/RANKING.md).

Set `opts.search = true` to compare the preset with three more ranking configurations using a fixed classifier before calibration. For additional Optuna proposals, set `opts.trials = 5` and install `optuna==4.5.0` for `python3` (`python` on Windows). Run `test_READER(true)` to check the optional bridge.

## Results at a glance

On the [six original datasets](docs/PAPER.md), both mean F1 metrics exceeded the published values in 18 of 18 settings with calibration and 4 of 18 with a fixed classifier. These are new grouped splits. Mirflickr uses reconstructed inputs.

In an earlier study with fixed linear SVMs, the two-update preset improved both mean F1 measures over the previous release in 14 of 15 dataset and feature-budget combinations. Corel5k at 60% was the exception. At 30%, the average gains over the previous ranking reselected for that budget were 0.0065 Macro-F1 and 0.0074 Micro-F1. See [the paired comparisons](docs/BENCHMARKS.md) for full-feature controls, timing and limitations.

## Repository guide

| Location | Purpose |
| --- | --- |
| [READER](READER.m) and [READERalg1](READERalg1.m) | Algorithm 2 with configurable initialization and Algorithm 1 with a joint constraint |
| [READER_select](READER_select.m) and [READER_stable](READER_stable.m) | Rank all raw columns before choosing a budget |
| [READER_fit](READER_fit.m) and [READER_predict](READER_predict.m) | Fit and apply a calibrated model |
| [benchmarks/](benchmarks/) | [Fixed classifier](benchmarks/benchmark_features.m), [ridge starts](benchmarks/benchmark_ranking.m), [stability](benchmarks/benchmark_stability.m), [Table 2](benchmarks/benchmark_paper.m), [solver checks](benchmarks/benchmark_claims.m), [ablations](benchmarks/benchmark_ablation.m), [prediction](benchmarks/benchmark_reader.m) and [timing](benchmarks/benchmark_speed.m) |
| [data/](data/) and [scripts/](scripts/) | Bundled Enron dataset, MIRFlickr converter and optional Optuna search |
| [internal/](internal/), [func/](func/) and [eval/](eval/) | Solver helpers, binary relevance classifiers and F1 metrics |
| [tests/](tests/) and [docs/](docs/) | Regression tests, experiments and fold-level results |

The original third-party code in `func/dr` and `func/liblinear` is retained for compatibility. The native workflow adds only the directories it needs. To use an external LIBLINEAR build, put compatible `libtrain` and `libpredict` binaries on the path and pass `struct('backend','liblinear')` to `BR`.

## Citation

Lu Sun, Mineichi Kudo and Keigo Kimura. [READER: Robust Semi-Supervised Multi-Label Dimension Reduction](https://doi.org/10.1587/transinf.2017EDP7184). *IEICE Transactions on Information and Systems*, E100-D(10), 2597–2604, 2017.

```bibtex
@article{sun2017reader,
  author  = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title   = {{READER}: Robust Semi-Supervised Multi-Label Dimension Reduction},
  journal = {IEICE Transactions on Information and Systems},
  year    = {2017},
  volume  = {E100-D},
  number  = {10},
  pages   = {2597--2604},
  doi     = {10.1587/transinf.2017EDP7184},
  url     = {https://doi.org/10.1587/transinf.2017EDP7184}
}
```
