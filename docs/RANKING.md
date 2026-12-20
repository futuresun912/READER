# Feature ranking and stability

[Usage](../README.md) · [Paper comparison and datasets](PAPER.md) · [Benchmark](../benchmarks/benchmark_ranking.m)

Increasing the ridge penalty at initialization improved both mean F1 scores on four of six datasets in this comparison. It reduced both scores on Mirflickr. The default remains **0.1**. Use 1 as a candidate when tuning on training data.

## Fixed classifier comparison

All three columns give **Macro-F1 / Micro-F1** on the same five grouped folds. Every classifier uses the same number of raw input columns, unweighted linear binary relevance, C = 1 and cutoff zero. Each random score averages three seeded permutations. The final column compares the mean Jaccard overlap of selected columns across all ten pairs of folds, for the two ridge scales.

| Dataset | Columns | Random | Scale 0.1 | Scale 1 | Jaccard 0.1 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enron | 601/1001 | 0.14436 / 0.47869 | 0.15016 / 0.50270 | 0.15182 / 0.50569 | 0.7020 / 0.6975 |
| Scene | 176/294 | 0.63805 / 0.62808 | 0.63964 / 0.62933 | 0.63910 / 0.63004 | 0.4757 / 0.5014 |
| Corel5k | 299/499 | 0.02957 / 0.13463 | 0.03128 / 0.14268 | 0.03160 / 0.14627 | 0.5362 / 0.5161 |
| Rcv1s1 | 566/944 | 0.17729 / 0.35652 | 0.18924 / 0.36351 | 0.18990 / 0.37042 | 0.5900 / 0.5175 |
| Tmc2007 | 300/500 | 0.47094 / 0.62070 | 0.51245 / 0.63856 | 0.52178 / 0.64749 | 0.6590 / 0.6641 |
| Mirflickr | 90/150 | 0.11187 / 0.28738 | 0.11424 / 0.29115 | 0.11320 / 0.28968 | 0.8333 / 0.8431 |

Giving each dataset equal weight, the changes from scale 0.1 to 1 were **+0.00173 Macro-F1** and **+0.00361 Micro-F1**. Both improved in 16 of 30 folds. Each preset beat the mean random subset on both metrics in all six dataset averages. The largest gain came from Tmc2007. On Scene the two metrics moved in opposite directions.

Mean Jaccard changed from 0.6327 to 0.6233. The chance-adjusted Kuncheva index changed from 0.4226 to 0.4026. The random means were 0.4282 and −0.0009. For d features, k retained columns and r shared columns, these indices are r / (2k − r) and (dr − k²) / (k(d − k)). A predictive gain can coincide with lower subset stability, especially on Rcv1s1. The folds share training examples. These statistics measure reproducibility of the selected sets, without identifying a ground-truth support.

## What changes

The [ridge start](../internal/reader_proxy.m) multiplies the squared Frobenius norm of the labeled input matrix by `ridgeScale` and divides by the smaller matrix dimension. This gives the penalty in the primal or dual ridge system. It changes the initial W only. Algorithm 2, both graphs, the two updates and ranking by row norm are unchanged. The retained count is independent of the ridge penalty.

```matlab
order = READER_select(X,Y,U,2017,1);
columns = order(1:round(.6*size(X,2)));

% Choose a scale using only labeled training groups for validation.
model = READER_fit(X,Y,U,struct('ridgeScale','auto'));
```

The automatic option holds out one quarter of the labeled training groups and also removes any copies of those inputs from the unlabeled pool. The two starts share the same graphs. The higher mean of the validation Macro-F1 and Micro-F1 wins, with ties going to 0.1. The classifier is calibrated after selecting the ranking. The final fit recomputes the ordering on all training rows. If combined with grid search or Optuna, the extra proposals use the default scale for their ridge starts. A numeric scale applies to every ridge candidate.

## Reproduce

Use GNU Octave 9.4 with a single BLAS thread and [the six input files](PAPER.md#reproduction). Seed 61937 creates five folds of distinct feature groups. The experiment labels 30% of each training fold and keeps 60% of columns. Fold i uses seed 61937 + i for labeled groups and that seed plus 0, 1000 and 2000 for the random subsets. The alternative scale was fixed before scoring these folds following exploratory runs on familiar datasets. This is a new partition of those corpora. It provides no independent external validation.

```matlab
setup_READER
study = benchmark_ranking('data/enron.mat');
means = mean(cat(3,study.metrics),3);  % F1 rows, five prediction rules

% Optional inner selection, using the same fixed classifier for scoring
s = benchmark_ranking('data/enron.mat',1,61937,.30,.60,true);
disp(s.metrics(:,s.autoIndex))
```

The table compares fixed choices. It uses neither automatic selection nor classifier calibration. The [paper comparison](PAPER.md) uses a different seed and the default scale.

## Automatic selection and a second partition

The optional inner comparison used the same six datasets, seed 61937 and fixed outer classifier. The validation fold chose scale 1 in 21 of 30 cases. That mean gain was **0.00128 Macro-F1 and 0.00353 Micro-F1** over always using scale 0.1. Both scores improved on Enron and Tmc2007. Scene lost on both. Corel5k and Rcv1s1 traded lower Macro-F1 for higher Micro-F1, and Mirflickr kept the default on every fold.

The last three columns below use the earlier seed 42527. They compare a fixed scale of 1 against 0.1 under three labeled fractions. They reuse the [Table 2 partitions](PAPER.md) and the same fixed classifier. All changes are **Macro-F1 / Micro-F1** relative to the matching scale 0.1 run. No classifier calibration is used.

| Dataset | Auto at 30%, seed 61937 | 10%, seed 42527 | 30%, seed 42527 | 50%, seed 42527 |
| --- | ---: | ---: | ---: | ---: |
| Enron | +0.00140 / +0.00360 | -0.00017 / -0.00060 | -0.00047 / +0.00153 | +0.00157 / +0.00227 |
| Scene | -0.00179 / -0.00097 | +0.00881 / +0.01013 | -0.00531 / -0.00469 | +0.00259 / +0.00294 |
| Corel5k | -0.00060 / +0.00236 | +0.00037 / -0.00141 | -0.00010 / +0.00354 | +0.00190 / +0.00297 |
| Rcv1s1 | -0.00063 / +0.00727 | -0.00272 / -0.00356 | +0.00170 / +0.00625 | +0.00753 / +0.00959 |
| Tmc2007 | +0.00933 / +0.00892 | +0.00610 / +0.00545 | +0.00738 / +0.00792 | +0.00861 / +0.00845 |
| Mirflickr | +0.00000 / +0.00000 | -0.00285 / -0.00394 | -0.00146 / -0.00221 | -0.00093 / -0.00148 |

The stronger fixed start improved both means in 9 of 18 settings on this second partition. Mirflickr was worse at all three rates. This mixed result is why both stronger shrinkage and automatic selection are optional. Pass 42527 and the desired labeled fraction to the benchmark to reproduce each comparison.
