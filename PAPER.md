# READER at the feature budget in Table 2

[Paper](https://doi.org/10.1587/transinf.2017EDP7184) · [Benchmark function](benchmark_paper.m) · [Algorithm checks](CLAIMS.md) · [Feature selection experiments](BENCHMARKS.md)

The study uses five of the six published datasets, three labeled fractions and 60% of the original features. Data availability determined coverage. All three fractions are reported for each dataset. It compares the same READER ranking with two prediction rules. The fixed classifier scores the selected features without classifier tuning. The calibrated classifier measures the full prediction pipeline.

## Held-out results

Entries are **Macro-F1 / Micro-F1**, with equal weight per test fold. The labeled percentage refers to groups in the training folds. The paper reports the best results from its own five-fold experiment. We used new grouped splits, a fixed ranking preset and a validation set drawn only from the training rows for calibration.

| Dataset | Labeled | Table 2 | Fixed classifier | Calibrated classifier |
| --- | ---: | ---: | ---: | ---: |
| Enron | 10% | 0.134 / 0.494 | 0.10514 / 0.47957 | 0.13462 / 0.52422 |
| Enron | 30% | 0.167 / 0.508 | 0.15254 / 0.49196 | 0.19156 / 0.55943 |
| Enron | 50% | 0.186 / 0.511 | 0.17096 / 0.49338 | 0.20093 / 0.57739 |
| Scene | 10% | 0.630 / 0.625 | 0.60681 / 0.59595 | 0.65755 / 0.64822 |
| Scene | 30% | 0.665 / 0.657 | 0.64483 / 0.63666 | 0.71281 / 0.70555 |
| Scene | 50% | 0.669 / 0.663 | 0.66008 / 0.65415 | 0.72911 / 0.72210 |
| Corel5k | 10% | 0.021 / 0.135 | 0.01720 / 0.12699 | 0.02702 / 0.21763 |
| Corel5k | 30% | 0.032 / 0.145 | 0.03040 / 0.14399 | 0.03896 / 0.23399 |
| Corel5k | 50% | 0.036 / 0.144 | 0.03408 / 0.14517 | 0.03846 / 0.25345 |
| Rcv1s1 | 10% | 0.137 / 0.338 | 0.12648 / 0.33567 | 0.21345 / 0.43228 |
| Rcv1s1 | 30% | 0.193 / 0.379 | 0.19480 / 0.36326 | 0.29530 / 0.47530 |
| Rcv1s1 | 50% | 0.219 / 0.381 | 0.21976 / 0.37192 | 0.32158 / 0.49613 |
| Tmc2007 | 10% | 0.468 / 0.607 | 0.48540 / 0.60712 | 0.55329 / 0.65282 |
| Tmc2007 | 30% | 0.524 / 0.651 | 0.51710 / 0.64092 | 0.58606 / 0.68334 |
| Tmc2007 | 50% | 0.531 / 0.671 | 0.52113 / 0.64821 | 0.59369 / 0.69228 |

| Comparison | Higher Macro-F1 | Higher Micro-F1 | Both higher |
| --- | ---: | ---: | ---: |
| Fixed vs Table 2 | 3/15 | 2/15 | 1/15 |
| Calibrated vs Table 2 | 15/15 | 15/15 | 15/15 |
| Calibrated vs fixed on identical folds | 15/15 | 15/15 | 15/15 |

Counts compare unrounded fold means with the published values at three decimals. A tie does not count as a win. Requiring a margin above 0.0005 on each metric gives 15 of 15 cases for the calibrated model.

Both predictors use the same labeled examples and the same selected columns within each fold. These paired gains reflect preprocessing, SVM settings and decision rules. They do not measure an improvement in feature ranking. The [preset development](BENCHMARKS.md#what-changed) used some of these datasets with a different seed. The original fold IDs are unavailable. This comparison does not establish statistical significance or reproduce the original hyperparameter search.

## Evaluation

1. Shuffle groups of identical feature rows with seed 42527 and assign them round-robin to five folds. Keep the same test groups at all three labeled fractions. With seed plus fold index, shuffle the remaining groups and label the first 10%, 30% or 50%, rounded to the nearest group. Use the rest as unlabeled training inputs.
2. Rank with the [two-update ridge preset](private/reader_preset.m). Use the first 60% of features, rounded to the nearest column. The fixed ranking policy uses the historical heat width √2. The paper used width 1 and a parameter search. Test inputs do not enter either graph, model selection or fitting.
3. Both predictors use [native binary relevance](func/BR.m) with linear squared-hinge SVMs and a regularized bias. The paper used LIBLINEAR. The fixed classifier uses equal class weights, C = 1 and a zero cutoff. It uses the selected raw columns.
4. [READER_fit](READER_fit.m) reserves one quarter of labeled groups for inner validation. It re-estimates the ranking on the remaining training data and compares eight linear SVM configurations, score cutoffs and optional filling of empty predictions. It maximizes the average of the two F1 metrics on validation rows and refits on all training data. No extra labeled rows, Optuna proposals or ranking search are used. [READER_predict](READER_predict.m) receives only the selected columns.
5. [Evaluation](eval/Evaluation.m) includes every label in Macro-F1, assigning zero when the denominator is zero. Micro-F1 pools counts within a fold. Neither test score enters candidate selection.

## Reproduction

Use GNU Octave 9.4 with one OpenBLAS thread to reproduce the seeded runs. MATLAB and Octave can produce different permutations. Run the example from the repository root. The result includes fold indices, selected columns, inner split, predictions and test labels. In each `metrics` matrix the rows are Macro-F1 and Micro-F1 and the columns are fixed and calibrated.

```matlab
s = benchmark_paper('data/enron.mat');
for k = 1:size(s,1)
    disp(s(k,1).rate)
    disp(mean(cat(3,s(k,:).metrics),3))
end

% One fold and a single labeled fraction
quick = benchmark_paper('data/enron.mat',1,42527,.30);
```

Use the [Enron, Scene and Corel5k files](BENCHMARKS.md#reproduce). Save [Rcv1s1](https://raw.githubusercontent.com/ZesenChen/multi-label-dataset/5f20611a8d70aa0de7eb6edf6cf568d271ed0043/rcv1subset1_top944.mat) as `data/rcv1s1.mat`.

For [Tmc2007](https://raw.githubusercontent.com/tsoumakas/mulan/43f6389095ad71984264db4387a8074b22bc7d4a/data/multi-label/tmc2007/tmc2007-500.arff), expand the sparse ARFF rows into a binary matrix with 522 columns. Store the first 500 columns as `data` and the transpose of the last 22 as `target` in `data/tmc2007.mat`. The file should contain 28,596 rows, 61,708 positive annotations and 1,341 distinct label sets. Other versions with the same dimensions can have different labels. This study excludes Mirflickr because the available input did not match the paper's feature and label definitions.

The following conversion applies to the pinned sparse binary ARFF above (SHA-256 `3ea7e95dd80a78a3e7d521d77c3371bfef888da1d364b5a3bb71c7222ad7f013`). Run it once from the repository root after saving that file under `data/`. It writes `data/tmc2007.mat`.

```matlab
text = fileread(fullfile('data','tmc2007-500.arff'));
rows = regexp(text,'(?m)^\{([^}]+)\}\r?$','tokens');
assert(numel(rows)==28596)
binaryRows = zeros(numel(rows),522,'uint8');
for i = 1:numel(rows)
    values = sscanf(strrep(rows{i}{1},',',' '),'%d',[2 Inf]);
    assert(all(values(2,:)==1) && all(values(1,:)>=0 & values(1,:)<522))
    binaryRows(i,1+values(1,:)) = 1;
end
data = binaryRows(:,1:500);
target = binaryRows(:,501:end)';
assert(nnz(target)==61708 && size(unique(target','rows'),1)==1341)
save(fullfile('data','tmc2007.mat'),'data','target','-v7')
```
