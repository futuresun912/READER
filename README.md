# READER

**Robust Semi-Supervised Multi-Label Dimension Reduction** ranks the original feature columns using labeled and unlabeled training examples. Keep the highest-ranked columns and use them with your own classifier, or fit the included linear binary relevance model.

[Paper](https://doi.org/10.1587/transinf.2017EDP7184) · [Experiments and results](BENCHMARKS.md) · [Original release](https://github.com/futuresun912/READER/tree/d678c9ba9c021d58a8dc588bd615e5c0a4599e63)

## Quick start

Run these commands from the repository root in MATLAB or GNU Octave. The default path uses the bundled Enron data and requires no toolboxes, compiled extensions or Python packages.

```matlab
test_READER
r = demo();  % Five grouped folds, 30% labeled, 30% of features
```

For a complete example with validation and 60% of the features, run `r = benchmark_reader('data/enron.mat');`. This takes longer because it trains several candidate models per fold.

## Use your own data

Supply labeled training rows `X` (n × d), their binary targets `Y` (labels × n), unlabeled training rows `U` and held-out rows `Xtest`. Both `U` and `Xtest` have d columns. Use 0/1 targets for ranking. Keep test examples out of both training matrices. If there are no unlabeled rows, use `U = []`.

### Rank columns

```matlab
opts = struct('seed',2017,'init','ridge','k',0.5,'maxIt',8,'epsIt',0);
[order,stats] = READER([X; U],X,Y,opts);
columns = order(1:max(1,round(0.6*size(X,2))));
XtrainSelected = X(:,columns);
XtestSelected = Xtest(:,columns);
```

- [READER](READER.m) implements Algorithm 2. The default start is random. Ridge and approximate lasso initialize the projection using training labels. Use `W0` for a custom starting matrix.
- [READERalg1](READERalg1.m) implements Algorithm 1 with the joint normalization of Eq. 13. Its generalized eigenproblem costs more and needs sufficient graph rank.
- `k` controls latent width as a fraction of labels. Choose how many **features** to keep by slicing `order`. See `help READER` for graph parameters, diagnostics and validation checkpoints.

### Select a model and predict

```matlab
opts = struct('dim',0.6,'seed',2017,'trials',0);
[model,report] = READER_fit(X,Y,U,opts);
[pred,scores] = READER_predict(model,Xtest);
addpath('eval')
f1 = Evaluation(pred,Ytest);  % [Macro-F1; Micro-F1]
```

[READER_fit](READER_fit.m) selects a ranking budget, SVM settings and decision rule on a held-out part of the labeled training data, then refits on all training rows. It needs at least two distinct labeled feature vectors. Save `model` for inference. Both outputs of [READER_predict](READER_predict.m) have labels in rows. Scores are signed margins.

For optional Optuna search, install `optuna==4.5.0` in the interpreter called by `python3` (`python` on Windows), run `test_READER(true)` and set `opts.trials = 5`. The fixed search is the default. [Benchmark results](BENCHMARKS.md) separate feature selection from classifier calibration and show when extra trials helped.

## Repository layout

- `reader_*.m` contains the graph, solver and prediction helpers.
- [func/BR.m](func/BR.m) trains linear SVMs. The optional `liblinear` backend needs compatible `libtrain` and `libpredict` binaries on the path. The demo uses the native solver.
- `eval/` contains F1 metrics and `tests/` contains regression tests. The original third-party directories under `func/` are retained for reference. No recursive path setup is needed.

## Citation

Lu Sun, Mineichi Kudo and Keigo Kimura. [READER: Robust Semi-Supervised Multi-Label Dimension Reduction](https://doi.org/10.1587/transinf.2017EDP7184). *IEICE Transactions on Information and Systems*, E100-D(10), 2597–2604, 2017.
