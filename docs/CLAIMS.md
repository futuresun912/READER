# READER paper checks

[Paper](https://doi.org/10.1587/transinf.2017EDP7184) · [Code guide](../README.md) · [Benchmark protocol and data](BENCHMARKS.md)

READER selects a shared subset of original features for multi-label prediction. The code implements both optimization algorithms from Section 4. The two algorithms handle the constraints differently. Neither certifies a global solution of the separately constrained problem in Eq. (7).

## From the paper to the code

| Claim | Implementation and check | Interpretation |
| --- | --- | --- |
| Joint selection, Section 3.2 | [READER](../READER.m) and [READERalg1](../READERalg1.m) sort the rows of W by decreasing Euclidean norm. [READER_fit](../READER_fit.m) retains the first m indices before any classifier preprocessing. | The row penalty encourages small norms. The top-m rule enforces an exact input budget. W can remain dense. |
| Unlabeled data and label structure, Eqs. (3)–(7) | [reader_graph](../internal/reader_graph.m) builds sparse unnormalized Laplacians. The feature graph uses all training inputs. Only labeled rows enter the label graph. [Graph tests](../tests/test_reader_graph.m) compare with direct distances. | Both graphs use a union of Euclidean neighbor lists, excluding self and preferring smaller indices on exact ties. Heat weights use exp(−distance²/σ²). The historical default is σ = √2. Set `sigma=1` for the paper. Cosine weights use binary label indicators, with zero weight for a zero vector. |
| Joint ℓ₂,₁ loss and regularization | Both solvers start with identity weights. Each residual row of XW − V and each row of αW gets weight 1/(2√(squared norm + eps)). [Reference updates](../tests/test_reader_solver.m) check both graph terms, W, V, scores and objectives. | Large residuals receive less weight. The reported objective uses unsmoothed norms. Downweighting alone gives no guarantee of better test F1. |
| Latent labels, Eq. (17) | [reader_prepare](../internal/reader_prepare.m) solves for V using the previous W, then solves for W using the new V. For γ = 0 it fixes V to the transposed indicator matrix as in Section 5.2. | The initial W is random by default in `READER`. [READER_select](../READER_select.m) uses a ridge start on centered label components and two updates. Its latent width is 90% of the label count rounded to at least one, which can equal the full count. |
| Prediction, Section 5.1 | [BR](../func/BR.m) trains binary relevance SVMs on selected raw columns in the fixed-classifier comparisons. [Evaluation](../eval/Evaluation.m) returns Macro-F1 and Micro-F1. | The optional linear label-space extension in Eq. (8) is outside this feature-selection implementation. Calibration in `READER_fit` is a separate prediction step. |

For an exact budget use `numFeatures`. The alternative `dim` rounds to the nearest column. Across 50 saved 60% models in the [two-seed benchmark](BENCHMARKS.md), passing only the selected columns to [READER_predict](../READER_predict.m) gave identical labels and margins. Replacing every discarded column by −100 also left them unchanged. [test_READER](../test_READER.m) checks both properties at multiple widths.

## Normalization and convergence

**Algorithm 1.** Let A = Wᵀ Xwᵀ Dx Xw W and B = Vᵀ Dy V. Eq. (7) requires A = B = I, so A + B = 2I. Eq. (13) instead requires A + B = I. The solver follows Eq. (13), computes the leading generalized eigenvectors of Eq. (15) and normalizes them in the joint metric. [Tests](../tests/test_reader_alg1.m) check the explicit eigenproblem. `stats.normalization` reports Frobenius residuals for the joint and two separate conditions. The largest joint residual in the ten paired folds below was 3.51 × 10⁻¹⁵ or less. Neither separate condition held to that tolerance.

**Algorithm 2.** Section 4.1 drops both constraints. With γ > 0 and free V, every term is nonnegative and W = V = 0 attains zero. This produces tied features. `stats.relaxedGap` reports the final objective above that minimum and is empty for fixed labels. The status `converged` only means the absolute change fell below `epsIt * max(1,abs(previous))`. The finite two-step preset does not require convergence.

## Measured results

All cells below use unweighted fold means of **Macro-F1 / Micro-F1**. The paired studies group identical inputs, exclude held-out groups from both graphs, label 30% of training groups and retain 30% of raw columns. The classifier uses C = 1 and cutoff zero. These are descriptive checks on specific partitions.

### Solver comparison and objective traces

[benchmark_claims](../benchmarks/benchmark_claims.m) uses seed 32729, five folds, α = β = γ = σ = 1, five neighbors and a latent fraction of 0.3. Each solver takes five updates. CPU seconds are medians for ranking including graph construction, measured in alternating order on a shared host with GNU Octave 9.4 and one OpenBLAS thread.

| Dataset | Algorithm 1 | Algorithm 2 | CPU seconds 1 / 2 |
| --- | ---: | ---: | ---: |
| Enron | 0.15155 / 0.46806 | 0.15590 / 0.46811 | 6.676 / 0.810 |
| Scene | 0.62608 / 0.62000 | 0.63593 / 0.62896 | 0.921 / 0.298 |

Algorithm 2 was faster in this fixed-work comparison. Figure 4 varies the labeled fraction and tunes parameters. Exact neighbor search still evaluates all pairs in blocks. For N training examples, n labeled examples, d features and L labels, dense distance work scales as O(N²d + n²L). The feature solve can cost O(d³), and sparse label solve cost depends on fill-in.

The independent Figure 5 diagnostic uses all rows for training, half the groups labeled, and 100 updates. Both objectives decreased at every step. The first relative change below 10⁻⁵ occurred at steps 36 and 27 on Enron and Scene, versus 37 and 52 in the paper. Final relaxed gaps were about 200,280 and 7,636. This run measures optimization only.

### Ranking controls

[benchmark_ablation](../benchmarks/benchmark_ablation.m) holds the released preset fixed with seed 30817. Entries average five folds per dataset, giving Enron, Scene and Corel5k equal weight.

| Ranking | Macro-F1 | Micro-F1 |
| --- | ---: | ---: |
| Released two-step ranking | 0.276410 | 0.411466 |
| Ridge start alone | 0.274321 | 0.407252 |
| Omit unlabeled rows | 0.276405 | 0.411223 |
| Remove feature graph (β = 0) | 0.276461 | 0.411759 |
| Use fixed labels (γ = 0) | 0.273533 | 0.409487 |
| Squared residual loss | 0.278120 | 0.412032 |
| Perturbed labels, released loss | 0.274401 | 0.406884 |
| Perturbed labels, squared residual loss | 0.274346 | 0.406110 |

Two updates improved both means over ridge alone and fixed labels on each dataset. The feature graph and unlabeled rows had mixed effects. The squared-loss control keeps unit residual weights and retains the feature penalty. The perturbation rotates label sets among 20% of labeled rows during ranking only. BR always receives clean labels. This stress test gives limited evidence for robustness and does not establish a consistent advantage over squared loss.

### Comparison with Table 2

The [release benchmarks](BENCHMARKS.md) use 30% labeled groups, 60% of columns for this comparison and two other seeds. The paper uses different splits, search and classifier settings.

| Dataset | Table 2 | Fixed classifier | Calibrated fit |
| --- | ---: | ---: | ---: |
| Enron | 0.167 / 0.508 | 0.1485 / 0.4970 | 0.1843 / 0.5661 |
| Scene | 0.665 / 0.657 | 0.6555 / 0.6466 | 0.7197 / 0.7104 |
| Corel5k | 0.032 / 0.145 | 0.0302 / 0.1448 | 0.0390 / 0.2383 |

The fixed-classifier means fall below these published values. The calibrated means exceed them, but the gain cannot be attributed to feature selection alone. These checks cover three of the paper's datasets and do not repeat its full baseline comparison or parameter search.

## Run the checks

Run from the repository root. The default calls check one fold on bundled Enron. The full calls below reproduce the solver and ablation protocols for one dataset. Repeat with the [other data files](BENCHMARKS.md#reproduce) for the reported aggregates.

```matlab
setup_READER
test_READER
quick = benchmark_claims();
control = benchmark_ablation();

s = benchmark_claims('data/enron.mat','full');
r = benchmark_ablation('data/enron.mat',1:5,30817);
methods = r(1).names
f1 = mean(cat(3,r.metrics),3)
```
