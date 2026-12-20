# Stability of READER feature rankings

[Selection API](../READER_stable.m) · [Benchmark](../benchmarks/benchmark_stability.m) · [Data](PAPER.md#reproduction) · [Ridge start comparison](RANKING.md)

In the primary comparison (seed 83291), the optional ranking with dispersion weight 0.5 improved top-60% Jaccard overlap on five of six datasets and full-order Spearman correlation on all six. Both fixed-classifier F1 means increased on Corel5k and Tmc2007. Across the six datasets, mean Macro-F1 fell by 0.00345 and mean Micro-F1 fell by 0.00034. Scene had the largest declines in both F1 scores. Rcv1s1 was the only dataset with lower 60% overlap. Compare predictive performance as well as overlap on training splits before adopting the option.

For an optional compromise, try weight 0.35. In a [follow-up on a new partition](#follow-up-on-a-new-partition), it improved both average F1 scores and all three average stability measures relative to the released preset on the same folds. The datasets were the same as in the primary experiment.

## Use

Run in the repository root. Supply labeled training rows X, training labels Y with one sample per column, and unlabeled training rows U. Use an empty array for U when none are available. Keep the same feature units across rows and meaningful relative scales across columns.

```matlab
[order,info] = READER_stable(X,Y,U,2017); % Defaults to weight 0.5
% To try the optional compromise, replace the preceding call with
% [order,info] = READER_stable(X,Y,U,2017,.35);
columns = order(1:round(.6*size(X,2)));
Xtrain = X(:,columns);
Xheldout = Xtest(:,columns);

% Aggregate only the two projection rankings
consensus = READER_stable(X,Y,U,2017,0);
```

The standard [READER_select](../READER_select.m) and [READER_fit](../READER_fit.m) defaults are unchanged. This function returns a feature order for use with a separate classifier. Calling READER_fit again would recompute its own order.

## Ranking rule

1. Train Algorithm 2 twice with the standard preset, two updates and relative ridge scales 0.1 and 1. Both fits share the same input and label graphs. Each ranks features by projection row norm.
2. Average the two ranks. Separately rank the population standard deviation of each input column across all labeled and unlabeled training rows. A larger spread ranks first.
3. Give the two-start average and dispersion rank equal weight. The optional fifth argument sets the dispersion weight in [0, 0.5]. Lower combined ranks are preferred. Equal component values have average ranks. Exact ties in the computed final score favor the two-start mean, then the original ranking score, then the smaller column index.

Dispersion is an engineering heuristic added after optimization. It was absent from the paper. It can favor high-variance noise, and it contributes little when all columns have equal variance. The original solver objective and both graph definitions remain unchanged. The extra solver pass costs time. It reuses the two graphs and requires no validation labels.

## Six-dataset check

The primary comparison uses seed 83291 to compare the original scale 0.1 with the optional ranking at weight 0.5. The first two numeric columns give **Macro-F1 / Micro-F1** with the same unweighted binary relevance classifier. The last three give **original → stabilized**. Jaccard and Kuncheva use the selected 60% of original columns, rounded to the nearest integer. Spearman uses the entire order.

| Dataset | Original F1 | Stabilized F1 | Jaccard | Kuncheva | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enron | 0.15262 / 0.50464 | 0.14896 / 0.50345 | 0.7119 → 0.8371 | 0.5786 → 0.7781 | 0.6824 → 0.9107 |
| Scene | 0.64135 / 0.63430 | 0.62370 / 0.61805 | 0.4903 → 0.6362 | 0.1464 → 0.4451 | 0.2041 → 0.6524 |
| Corel5k | 0.02784 / 0.13802 | 0.02812 / 0.14436 | 0.5393 → 0.6452 | 0.2532 → 0.4618 | 0.3633 → 0.6060 |
| Rcv1s1 | 0.19619 / 0.36842 | 0.19207 / 0.37083 | 0.6194 → 0.6074 | 0.4127 → 0.3898 | 0.5754 → 0.5795 |
| Tmc2007 | 0.51479 / 0.63921 | 0.52104 / 0.64878 | 0.6828 → 0.7847 | 0.5283 → 0.6983 | 0.7195 → 0.8787 |
| Mirflickr | 0.11324 / 0.28846 | 0.11145 / 0.28555 | 0.8331 → 0.8852 | 0.7722 → 0.8472 | 0.9327 → 0.9801 |

## Controls

The gain in overlap came mainly from including the training standard deviation. Averaging only the two solver rankings reduced mean 60% Jaccard and full-order Spearman relative to the 0.1 preset. Ranking by dispersion alone was even more stable than the blend but gave the lowest mean F1 on both metrics.

Each dataset has equal weight. The dispersion-only control uses no labels to rank features. Its stability can be high because the five training pools overlap. The 10% and 30% columns inspect the ordering at smaller budgets. Both prefix overlaps increased on all six datasets for the stabilized ranking compared with scale 0.1. Classifier scores below use the 60% budget only.

| Ranking | Macro-F1 | Micro-F1 | Jaccard 10% | Jaccard 30% | Jaccard 60% | Kuncheva 60% | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original scale 0.1 | 0.27434 | 0.42884 | 0.31540 | 0.43960 | 0.64613 | 0.44857 | 0.57959 |
| Scale 1 | 0.27556 | 0.43251 | 0.37294 | 0.45313 | 0.62549 | 0.40611 | 0.55320 |
| Two READER ranks | 0.27500 | 0.43054 | 0.32742 | 0.45226 | 0.62502 | 0.40534 | 0.54124 |
| Dispersion alone | 0.26111 | 0.41654 | 0.94334 | 0.93373 | 0.95256 | 0.93856 | 0.99290 |
| Stabilized | 0.27089 | 0.42850 | 0.45277 | 0.57877 | 0.73263 | 0.60338 | 0.76788 |

### Effect of the dispersion weight

The secondary analysis uses the same trained projections and a lower weight of 0.2 on dispersion. Its remaining weights are 0.4 for each READER rank. This check was added after launching the primary runs, before reading their scores. The five metrics below are equally weighted dataset means. The last column counts datasets for which both mean F1 scores improved over the original 0.1 preset.

| Dispersion weight | Macro-F1 | Micro-F1 | Jaccard 60% | Kuncheva 60% | Spearman | Both F1 higher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.27500 | 0.43054 | 0.62502 | 0.40534 | 0.54124 | 3/6 |
| 0.2 | 0.27625 | 0.43237 | 0.63224 | 0.41540 | 0.56425 | 3/6 |
| 0.5 | 0.27089 | 0.42850 | 0.73263 | 0.60338 | 0.76788 | 2/6 |

The lower weight had higher average Macro-F1 and Micro-F1 than the original preset. It also improved 10% and 30% overlap on average, but its mean 60% overlap and full-order correlation fell below the original preset. Select the weight using a training-only comparison that reflects the intended feature budget.

To repeat the sensitivity check, use the sixth argument of the benchmark. The fifth order in each returned record uses the new weight.

```matlab
setup_READER
lower = benchmark_stability('data/enron.mat',1:5,83291,.30,.60,.2);
```

## Follow-up on a new partition

After seeing the 0.2 and 0.5 results on seed 83291, we chose their midpoint, **0.35**, before scoring seed **93487**. Each READER ranking receives weight 0.325. The standard deviation rank receives 0.35. The comparison uses a second grouped five-fold partition of the **same six datasets**. Each fold labels 30% of training groups and retains 60% of input columns. Both rankings use identical examples and fixed classifiers.

Compare the two rankings **within this table**. The earlier tables use different training and test groups, so they cannot establish whether 0.35 outperforms 0.2 or 0.5. The F1 columns give Macro-F1 / Micro-F1. Stability columns show the released 0.1 ridge preset → the optional 0.35 dispersion weight. The mean gives each dataset equal weight.

| Dataset | Preset F1 | Weight 0.35 F1 | Jaccard 60% | Kuncheva 60% | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enron | 0.15090 / 0.49792 | 0.15305 / 0.50008 | 0.71259 → 0.78846 | 0.57986 → 0.70395 | 0.68788 → 0.85605 |
| Scene | 0.65385 / 0.64530 | 0.65085 / 0.64309 | 0.48547 → 0.55156 | 0.13646 → 0.27944 | 0.20660 → 0.42929 |
| Corel5k | 0.02883 / 0.14179 | 0.02982 / 0.14676 | 0.53902 → 0.51592 | 0.25150 → 0.20310 | 0.35369 → 0.33460 |
| Rcv1s1 | 0.18649 / 0.36698 | 0.18939 / 0.37119 | 0.59271 → 0.52221 | 0.36110 → 0.21594 | 0.54562 → 0.38003 |
| Tmc2007 | 0.51436 / 0.64043 | 0.52774 / 0.65188 | 0.67012 → 0.71055 | 0.50583 → 0.57667 | 0.72230 → 0.78282 |
| Mirflickr | 0.11471 / 0.29243 | 0.11346 / 0.28996 | 0.86179 → 0.90490 | 0.81389 → 0.87500 | 0.94022 → 0.97497 |
| Mean | 0.27486 / 0.43081 | 0.27738 / 0.43383 | 0.64362 → 0.66560 | 0.44144 → 0.47568 | 0.57605 → 0.62629 |

Both F1 means rose on four datasets. Jaccard, Kuncheva and Spearman rose together on a different set of four. Enron and Tmc2007 improved on all five measures. Scene and Mirflickr gained stability but lost F1. Corel5k and Rcv1s1 gained F1 but lost stability. Tmc2007 contributed the largest F1 increase. Top-10% Jaccard rose on all six datasets, averaging 0.33488 → 0.40526. Top-30% Jaccard rose on four, averaging 0.42770 → 0.49477. These two smaller budgets measure overlap only.

To repeat the follow-up on the bundled dataset, run the public benchmark from the repository root. It also scores the three control rankings. Compare columns 1 and 5 and use `study = check` in the [stability calculation](#reproduce) below.

```matlab
setup_READER
check = benchmark_stability('data/enron.mat',1:5,93487,.30,.60,.35);
f1 = mean(cat(3,check.metrics),3);
disp(f1(:,[1 5]))
```

This check measures sensitivity to the split on familiar data. Validate the weight on your own training folds before freezing the feature set. The default weight in `READER_stable` remains 0.5.

## Reproduce

Use GNU Octave 9.4 with single-threaded BLAS. For the primary comparison, seed 83291 shuffles groups of identical inputs and assigns them round-robin to five folds. The follow-up repeats that procedure with seed 93487. The seed plus fold index selects 30% of the training groups as labeled. Only training rows enter graph construction, ranking and spread estimation. The classifier uses the selected raw columns, C = 1 and cutoff zero. Each arm uses the same folds, feature budget and hyperparameters. The design was fixed before scoring this partition, following development on older splits of these corpora. Results are descriptive. The training folds overlap.

```matlab
setup_READER
study = benchmark_stability('data/enron.mat');
f1 = mean(cat(3,study.metrics),3);   % Rows are Macro-F1 and Micro-F1
disp(f1(:,[1 5]))                    % Original and stabilized orders
```

In each fold, `study.profile.orders` and `study.columns` contain all five arms in the order of the control table. To reproduce stability, average over all ten unordered pairs of folds. For sets of size k drawn from d columns, sharing r columns, Jaccard = r/(2k−r) and Kuncheva = (dr−k²)/(k(d−k)). Spearman is the Pearson correlation of inverse order permutations. A high score measures agreement across these training samples, without identifying a uniquely correct subset.

The following code prints Jaccard, Kuncheva and Spearman for the standard preset and the new ranking, in that order. It assumes at least two folds and a budget smaller than the full width. After running the relevant benchmark, set `study = lower` for 0.2 or `study = check` for 0.35 before running the next block.

```matlab
pairs = nchoosek(1:numel(study),2);
d = size(study(1).profile.orders,1);
k = size(study(1).columns,1);
for arm = [1 5]
    scores = zeros(size(pairs,1),3);
    for j = 1:size(pairs,1)
        a = study(pairs(j,1)).profile.orders(:,arm);
        b = study(pairs(j,2)).profile.orders(:,arm);
        r = numel(intersect(a(1:k),b(1:k)));
        [~,ra] = sort(a);
        [~,rb] = sort(b);
        rho = 1 - 6*sum((ra-rb).^2)/(d*(d^2-1));
        scores(j,:) = [r/(2*k-r), (d*r-k^2)/(k*(d-k)), rho];
    end
    disp(mean(scores,1))  % Jaccard, Kuncheva, Spearman
end
```
