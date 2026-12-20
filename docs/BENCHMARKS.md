# READER benchmarks

[Fold-level results](benchmark_folds.csv) · [Previous release](https://github.com/futuresun912/READER/tree/9a0ce08d19e5db36cf3d4abaa06deabf9cb42ef6) · [Earlier comparison with the paper](https://github.com/futuresun912/READER/blob/9a0ce08d19e5db36cf3d4abaa06deabf9cb42ef6/BENCHMARKS.md)

## Feature selection with the classifier held fixed

Each cell gives **Macro-F1 / Micro-F1** averaged over two grouped five-fold runs. All methods use unscaled columns, unweighted binary relevance with squared-hinge linear SVMs, a regularized unit bias, C = 1 and threshold zero. The previous release selects its ranking at each budget. The new release takes all three prefixes from a single ranking per training fold.

| Dataset | Retained | Previous | READER_select | Random | All features |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enron | 10% | 0.1338 / 0.4552 | 0.1482 / 0.4636 | 0.1208 / 0.4124 | 0.1478 / 0.4988 |
| Scene | 10% | 0.5168 / 0.5307 | 0.5749 / 0.5756 | 0.5127 / 0.5186 | 0.6540 / 0.6447 |
| Corel5k | 10% | 0.0089 / 0.0448 | 0.0106 / 0.0593 | 0.0025 / 0.0208 | 0.0342 / 0.1721 |
| Emotions | 10% | 0.4024 / 0.4585 | 0.4558 / 0.5102 | 0.3876 / 0.4457 | 0.5871 / 0.6008 |
| Yeast | 10% | 0.2876 / 0.5919 | 0.2914 / 0.5941 | 0.2464 / 0.5615 | 0.3644 / 0.6118 |
| Enron | 30% | 0.1502 / 0.4834 | 0.1543 / 0.4904 | 0.1403 / 0.4523 | 0.1478 / 0.4988 |
| Scene | 30% | 0.6433 / 0.6380 | 0.6469 / 0.6398 | 0.6427 / 0.6385 | 0.6540 / 0.6447 |
| Corel5k | 30% | 0.0202 / 0.1022 | 0.0206 / 0.1115 | 0.0154 / 0.0788 | 0.0342 / 0.1721 |
| Emotions | 30% | 0.5391 / 0.5690 | 0.5564 / 0.5849 | 0.5333 / 0.5599 | 0.5871 / 0.6008 |
| Yeast | 30% | 0.3240 / 0.6151 | 0.3310 / 0.6180 | 0.3043 / 0.5998 | 0.3644 / 0.6118 |
| Enron | 60% | 0.1480 / 0.4948 | 0.1485 / 0.4970 | 0.1467 / 0.4787 | 0.1478 / 0.4988 |
| Scene | 60% | 0.6492 / 0.6408 | 0.6555 / 0.6466 | 0.6495 / 0.6417 | 0.6540 / 0.6447 |
| Corel5k | 60% | 0.0323 / 0.1479 | 0.0302 / 0.1448 | 0.0298 / 0.1363 | 0.0342 / 0.1721 |
| Emotions | 60% | 0.5797 / 0.5951 | 0.5824 / 0.6012 | 0.5785 / 0.5967 | 0.5871 / 0.6008 |
| Yeast | 60% | 0.3462 / 0.6190 | 0.3510 / 0.6192 | 0.3352 / 0.6103 | 0.3644 / 0.6118 |

Across the five datasets, retaining 10% improved the two means by 0.0263 and 0.0244 relative to the previous release. At 30% the gains were 0.0065 and 0.0074. At 60% they were 0.0024 and 0.0022. These are averages of paired differences with equal dataset weights.

The new ranking scored higher than the random subset in both metrics in all 15 cells. It improved both means over the previous ranking in 14 cells. **Corel5k at 60% regressed on both metrics.** All features often performed better, especially at small budgets. Selection trades predictive performance for a smaller input.

## Prediction after calibration

This comparison uses 60% of the columns. Each release fits its own ranking and downstream classifier. The new model uses exactly the same columns as the 60% entry above.

| Dataset | Previous fit | Current fit |
| --- | ---: | ---: |
| Enron | 0.1754 / 0.5652 | 0.1843 / 0.5661 |
| Scene | 0.7154 / 0.7060 | 0.7197 / 0.7104 |
| Corel5k | 0.0292 / 0.2495 | 0.0390 / 0.2383 |
| Emotions | 0.6091 / 0.6222 | 0.6162 / 0.6261 |
| Yeast | 0.4401 / 0.6182 | 0.4499 / 0.6152 |

Mean Macro-F1 increased on all five datasets. Mean Micro-F1 decreased on Corel5k and Yeast. On Corel5k the average number of labels with at least one true positive per fold rose from 43.4 to 66.4. For applications that prioritize pooled counts, inspect both metrics before choosing a decision rule.

## What changed

- **Ranking.** The new preset uses Algorithm 2, α = 1, β = 0.1, γ = 0.1, k = 0.9, five neighbors and two updates. Ridge regression on the leading centered label components initializes W. Input columns are ordered by decreasing row norm of the updated W. The preset was chosen using a development sweep with split seed 2017 and a linear ridge proxy. The two reported split seeds were held out from this sweep.
- **Optional search.** With `search = true`, a fixed BR classifier scores four candidates on a training-side holdout. Besides the preset, candidates use approximate lasso (γ = 0.1, k = 0.5, two updates), ridge (γ = 10, k = 0.5, two updates) and a random start (γ = 10, k = 0.1, eight updates). Positive `trials` adds Optuna TPE proposals. Python receives the seed and previous extra-trial validation scores. Neither optional mode is used for the new results above.
- **Prediction.** [READER_fit](../READER_fit.m) compares eight linear SVM settings after fixing the ranking. It first tests shared cutoffs with and without empty-set repair. [Calibration](../internal/reader_calibrate.m) may adjust a cutoff for labels with training frequencies below 1%, from 1% to below 5%, or at least 5%. Each band needs at least three seen labels and ten validation positives. An adjustment must improve mean validation F1 by more than 0.002. Refit uses all training rows and preserves the chosen label cutoffs.
- **Implementation.** Blocked nearest-neighbor calculations exploit sparse indicators and exclude self-neighbors. Algorithm 2 skips intermediate objective products on fixed-budget calls that do not request diagnostics. [BR](../func/BR.m) shares linear algebra across labels and uses sparse products for low-density data. Signed and indicator targets produce the same graph. Algorithm 1 retains the joint normalization in Eq. 13.

## Efficiency

The following table measures a complete `READER_fit` call at 60% on fold 1 with split seed 9127. Each cell is the median CPU time in seconds over three alternating comparisons on one BLAS thread. Input loading and prediction are excluded. The new default uses four ranking updates including validation and refitting, plus nine BR fits. The previous default used 18 ranking updates before refitting and eleven BR fits in total.

| Dataset | Previous | Current | Ratio |
| --- | ---: | ---: | ---: |
| Enron | 5.016 | 3.400 | 1.48× |
| Scene | 1.005 | 1.232 | 0.82× |
| Corel5k | 58.779 | 35.328 | 1.66× |
| Emotions | 0.200 | 0.181 | 1.11× |
| Yeast | 0.635 | 0.493 | 1.29× |

This measures the combined change in search policy and implementation. A separate comparison used identical two-step ridge options and five timed repetitions after warm-up. The full feature orders agreed on all five inputs. Ranking alone ran 1.28× faster on Scene and 1.16× faster on Corel5k. Ratios were 0.90× on Enron, 0.80× on Emotions and 0.96× on Yeast. The host was shared and small timing differences varied across repeats.

## Evaluation protocol

1. Use GNU Octave 9.4 and one OpenBLAS thread. Group identical feature vectors and shuffle groups with seed 9127 or 20271. Assign groups round-robin to five folds. Use seed plus fold number to sample 30% of training groups as labeled. Keep the remaining training groups as unlabeled data. Training graphs exclude all test rows.
2. Retain the nearest integer to 10%, 30% or 60% of the original width, at least one column. A seeded random permutation supplies the matched random subsets. All-feature controls use the original column order.
3. When selection requires validation, reserve one quarter of the labeled training groups. Exclude copies of those rows from the inner unlabeled pool. Favor the first candidate attaining the best mean of Macro-F1 and Micro-F1. Refit on the entire training partition.
4. Count a zero-denominator F1 as zero. Macro-F1 averages all labels. Micro-F1 pools counts within each fold. Report unweighted fold means. The two partitions reuse the same examples and the datasets informed development. These descriptive comparisons do not establish statistical significance or reproduce the original paper's splits.

The CSV uses `latest`, `random` and `all` for the fixed-classifier controls. `prior` takes prefixes of the previous model selected at 60%. At 10% and 30% the main table instead uses `prior_reselected`, which reruns the previous ranking selection at the requested budget. `tuned` and `prior_tuned` cover the two complete fits. `labels_hit` counts labels with a true positive in the fold.

## Reproduce

[Enron](../data/enron.mat) is bundled. For the other datasets, place [Scene](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/scene.mat), [Corel5k](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/corel5k.mat), [Emotions](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/emotions.mat) and [Yeast](https://raw.githubusercontent.com/futuresun912/MLC_Matlab/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data/yeast.mat) in `data/`. Start in the repository root and run each dataset with both seeds.

```matlab
setup_READER
file = 'data/enron.mat';
for seed = [9127 20271]
    s = benchmark_features(file,1:5,seed);
    r = benchmark_reader(file,struct('seed',seed,'dim',0.60));
    for i = 1:5
        assert(isequal(s(i).order,r(i).report.order))
        assert(isequal(s(i).selected(3).predictions,r(i).methods(3).predictions))
    end
end
```

For a faster smoke test, request only fold 1 in both calls. To reproduce the previous release, run `git worktree add --detach ../READER-previous 9a0ce08d19e5db36cf3d4abaa06deabf9cb42ef6` and start a fresh session there. Use the same MAT files. Run `benchmark_reader` with each seed and `dim` equal to 0.1, 0.3 and 0.6. Without the optional original checkout, method 3 is the selected ranking with fixed BR and method 4 is the complete fit. The older `benchmark_speed` utility targets the 2017 release only. MATLAB and Octave can generate different permutations from the same seed.
