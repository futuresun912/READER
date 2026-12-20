# READER

[![MATLAB and Octave checks](https://github.com/futuresun912/READER/actions/workflows/reader.yml/badge.svg?branch=master)](https://github.com/futuresun912/READER/actions/workflows/reader.yml)
[![DOI](https://img.shields.io/badge/DOI-10.1587%2Ftransinf.2017EDP7184-blue)](https://doi.org/10.1587/transinf.2017EDP7184)

**Robust Semi-Supervised Multi-Label Dimension Reduction** ranks original input columns using labeled and unlabeled training rows. Compute one ranking, choose how many columns to retain, and use them with any classifier.

[Table 2 comparison](PAPER.md) · [Ranking and stability](RANKING.md) · [Paper claims and checks](CLAIMS.md) · [Results and protocol](BENCHMARKS.md) · [Fold-level data](benchmark_folds.csv) · [Original release](https://github.com/futuresun912/READER/tree/d678c9ba9c021d58a8dc588bd615e5c0a4599e63)

## Quick start

Run from the repository root in MATLAB or GNU Octave. The default workflow uses the bundled Enron dataset and requires no toolboxes, Python packages or compiled extensions.

```matlab
test_READER
study = demo();  % Five folds, fixed classifier, three feature budgets
```

For a single fold, run `study = benchmark_features('data/enron.mat',1);`.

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

## Fit and predict

```matlab
opts = struct('dim',0.30,'seed',2017);
[model,report] = READER_fit(X,Y,U,opts);
[pred,scores] = READER_predict(model,Xtest);
addpath('eval')
f1 = Evaluation(pred,Ytest);  % [Macro-F1; Micro-F1]
```

The default fit uses the same feature order as `READER_select` with the same seed. It selects linear SVM settings and thresholds on a grouped holdout inside the labeled training budget, then refits. It needs at least two distinct labeled inputs. Save `model` for inference. Predictions and signed margins have shape L × t.

For an exact count, replace `dim` with `numFeatures`. The fractional option rounds to the nearest column, keeping at least one. After fitting, only the chosen raw columns are needed in `model.columns` order.

```matlab
model = READER_fit(X,Y,U,struct('numFeatures',m));
Z = Xtest(:,model.columns);
[pred,scores] = READER_predict(model,Z,'selected');
```

Use `opts.ridgeScale = 1` for stronger shrinkage at initialization or `opts.ridgeScale = 'auto'` to choose between 0.1 and 1 using only the inner training split and its validation groups. The default remains 0.1. See [the fixed-classifier test](RANKING.md).

Set `opts.search = true` to compare four ranking configurations using a fixed classifier before calibration. For additional Optuna proposals, set `opts.trials = 5` and install `optuna==4.5.0` for `python3` (`python` on Windows). Run `test_READER(true)` to check the optional bridge.

## Results at a glance

On the [six original datasets](PAPER.md), both mean F1 metrics exceeded the published values in 18 of 18 settings with calibration and 4 of 18 with a fixed classifier. These are new grouped splits. Mirflickr uses reconstructed inputs.

In an earlier study with fixed linear SVMs, the two-update preset improved both mean F1 measures over the previous release in 14 of 15 dataset and feature-budget combinations. Corel5k at 60% was the exception. At 30%, the average gains over the previous ranking reselected for that budget were 0.0065 Macro-F1 and 0.0074 Micro-F1. See [the paired comparisons](BENCHMARKS.md) for full-feature controls, timing and limitations.

## Code guide

| Entry point | Purpose |
| --- | --- |
| [READER](READER.m) · [READERalg1](READERalg1.m) | Algorithm 2 with configurable initialization and checkpoints, or Algorithm 1 with the joint constraint |
| [READER_fit](READER_fit.m) · [READER_predict](READER_predict.m) | Train once and predict on unseen rows |
| [benchmark_features](benchmark_features.m) | Compare ranked prefixes with random subsets and all columns |
| [benchmark_ranking](benchmark_ranking.m) | Compare two ridge starts and three random subsets with the same classifier |
| [benchmark_paper](benchmark_paper.m) | Compare fixed and calibrated predictions using 60% of features at three labeled fractions |
| [benchmark_claims](benchmark_claims.m) · [benchmark_ablation](benchmark_ablation.m) | Check solver constraints, objective traces and feature ranking controls |
| [benchmark_reader](benchmark_reader.m) · [benchmark_speed](benchmark_speed.m) | Compare prediction workflows or time the original solver |
| [func/BR.m](func/BR.m) · [eval](eval/) | Binary relevance and F1 metrics |
| [private](private/) · [tests](tests/) | Internal selection routines and regression tests |

The original third-party code in `func/dr` and `func/liblinear` is retained for compatibility. The native workflow adds only the directories it needs. To use an external LIBLINEAR build, put compatible `libtrain` and `libpredict` binaries on the path and pass `struct('backend','liblinear')` to `BR`.

## Citation

Lu Sun, Mineichi Kudo and Keigo Kimura. [READER: Robust Semi-Supervised Multi-Label Dimension Reduction](https://doi.org/10.1587/transinf.2017EDP7184). *IEICE Transactions on Information and Systems*, E100-D(10), 2597–2604, 2017.
