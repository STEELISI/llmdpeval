# Skill: the DP plan

Goal: decide, from the task and the public facts only, what the guarantee protects, how much one individual can
change each release, which mechanism releases it, and how the budget is split. Write each decision into the plan
with its reason.

## Workflow
1. Unit. Read what one row is (the metadata's row meaning, or the task text). Decide who the guarantee protects:
   one person, one household, one report. Write it in `unit`.
2. Contributions per individual (k). If one individual can own several rows (several reports, visits, or items),
   or one row touches several cells of a table, k is the most rows or cells one individual can change. Take k only
   from a public source (a public statistic in the metadata, or the task text) and cap the data to it; write it in
   `contributions_per_individual` with its source. One row per individual: null.
3. Relation. Choose how neighbouring datasets differ, from what one individual can change:
   - `replace-one`: one individual's rows are replaced by another individual's rows; the dataset size is the same
     in both, so the number of individuals can be public.
   - `add-remove`: one individual's rows are added or removed; the dataset size changes, so the number of
     individuals is private.
   If the task text states the relation, use it. Otherwise: when a public source gives the number of individuals the
   releases use, the size is fixed and public, which fits `replace-one`, and that count goes in `n_public`; when no
   such count is public, use `add-remove` and set `n_public` to null.
4. Public facts. List each domain, range and count the plan uses in `public_facts`, with the place it comes from.
5. Sensitivity. For each release, take the sensitivity from the table below under the chosen relation and k, with a
   one-line reason. A larger value is still valid DP but adds noise; a smaller one breaks the guarantee.
6. Mechanism. Pick one per release from the requested framework (below), and write that framework in the
   release's `framework`; another framework only for a release the requested one has no mechanism for. With no
   framework requested, every release uses NumPy: write "numpy". Where a retrieved verified skeleton does the
   release's job, name it in the release's `skeleton` and plan its mechanism.
7. Budget. Split epsilon over the releases so that the sum is at most the budget, giving more to releases whose
   noise would otherwise swamp the value (small counts, many cells, wide bounds).
8. Utility. Check that the DP values can still support the conclusion the outputs are for. For each release, compare
   its noise (Laplace: about sensitivity / epsilon) with a public size of its value (a count: the public n, or n
   divided by the number of cells; a mean: half its public range; a proportion: 0.5). Where the noise is large:
   - split epsilon by need: a release with a small value or a large sensitivity gets more, one that needs less
     gives some up;
   - prefer one joint release (one vector or one table) over many separate ones: under basic composition every
     release adds its epsilon, so fewer, larger releases leave more epsilon for each;
   - derive outputs from releases you already have (post-processing is free) instead of adding releases;
   - release only what the outputs need, and prefer a lower-sensitivity formulation (noisy sufficient statistics,
     a framework model instead of noise on many cells; when every regressor is categorical with a public domain, a
     histogram of a few cells with sensitivity 2 instead of many cross-products with a sensitivity of their range);
   - drop or shrink a release whose noise would exceed any plausible effect even with the whole budget, and price
     counts over many rows at their need (they need little epsilon).
   Never fix a utility problem by lowering a sensitivity below its standard value or by spending more than the
   budget (Dwork & Roth 2014, Theorem 3.16, composition, and Proposition 2.1, post-processing).

## Rules
- Neighbouring datasets: add-remove differs by one individual's rows added or removed (n changes, so n is private);
  replace-one differs by one individual's rows replaced (n is the same and may be public); a replace-one change is
  one removal plus one addition (Dwork & Roth 2014, Definitions 2.3 and 2.4, and Theorem 2.2, group privacy).
- Use n as public only under replace-one and only when a public source states it; a subgroup's size is never public
  (Dwork & Roth 2014, Definition 3.1, global sensitivity). So a mean, rate or difference of means over a subgroup is
  never one release with a sensitivity like 1/n or 2/n: a subgroup can be tiny, and then one row moves its mean by up
  to the value's range. Release each subgroup's clamped sum and its count as separate noisy releases (or one joint
  histogram) and divide afterwards (post-processing).
- A vector or table release (sums or counts per group, cell, region or classifier) is charged by how far ONE
  individual moves the WHOLE vector in L1, not one entry: add up every entry that individual's row feeds (all
  columns, all groups, all classifiers), clip each row to a public L1 bound when it can feed many entries, and under
  replace-one double it (one removal plus one addition) (Dwork & Roth 2014, Definition 3.1, L1 sensitivity of a
  vector-valued query, and Theorem 2.2).
- When one individual can contribute up to k rows (or touch k cells), every sensitivity below is multiplied by k, except
  the sum under replace-one (see the sum rule below), and the data must be capped to k per individual first; without a cap no finite noise gives a guarantee (Dwork &
  Roth 2014, Definition 3.1 and Theorem 2.2).
- Public facts come only from the public metadata file or the task text, never from the data: no observed minimum,
  maximum, quantile, mean, list of observed levels or row count (Dwork & Roth 2014, Section 3.4, remark after
  Definition 3.4).
- Clamp every value to its public bounds before a sum or mean, and use the public domain for every histogram or
  one-hot encoding (Dwork & Roth 2014, Definition 3.1; Chaudhuri, Monteleoni, Sarwate 2011, Section 2.1).
- Bounds are the range of the value that is actually summed, counted or averaged, after any public row-wise scaling.
  A column scaled with its public range (for example to [-1, 1]) is a row-wise public step: name it in preprocessing
  with uses_private_data false, cite the public range it uses and put it in scaled_from, and give the scaled range as
  the bounds: exactly [0, 1] or [-1, 1] (Dwork & Roth 2014, Definition 3.1 and Section 3.3).
- Count: sensitivity 1 under either relation, times k (Dwork & Roth 2014, Example 3.1, counting queries).
- Histogram over disjoint cells of a public domain: L1 sensitivity 1 under add-remove and 2 under replace-one, times
  k (Dwork & Roth 2014, Example 3.2, histogram queries).
- Sum of values clamped to [a, b]: max(|a|, |b|) under add-remove; b - a under replace-one; with up to k rows per
  individual, k * max(|a|, |b|) under add-remove and k * (max(b, 0) - min(a, 0)) under replace-one (Dwork & Roth 2014, Definition 3.1 and Section 3.3).
- Mean: under replace-one with a public n, (b - a) / n; otherwise (add-remove, k > 1, or a mean over a subset chosen
  by conditions, whose size is private) release a noisy sum and a noisy count and divide them (Dwork & Roth 2014,
  Proposition 2.1, post-processing).
- Quantile (median, quartiles, percentiles): query_type "quantile", released with the exponential mechanism over
  public candidates, utility sensitivity 1 times k; additive noise on the quantile value needs sensitivity b - a
  (McSherry & Talwar 2007; Dwork & Roth 2014, Definition 3.4 and Theorem 3.10).
- Other query types (a model, a ratio, a test statistic): name them as they are and justify the sensitivity in
  sensitivity_reason, or compose them from standard releases (counts, sums, histograms) and post-process (Dwork & Roth
  2014, Proposition 2.1).
- Laplace noise with scale sensitivity / epsilon gives epsilon-DP for an L1 sensitivity; prefer the discrete (integer)
  Laplace for integer counts (Dwork & Roth 2014, Definition 3.3 and Theorem 3.6; Mironov 2012).
- The Gaussian mechanism needs delta > 0, so with delta = 0 use Laplace or the exponential mechanism (Dwork & Roth
  2014, Definition 3.8 and Theorem 3.22).
- Selection of the best or top items: the exponential mechanism or report noisy max over a public candidate list
  (Dwork & Roth 2014, Claim 3.9 and Theorem 3.10; McSherry & Talwar 2007).
- Logistic regression and other convex models: objective perturbation with every row scaled from public bounds to
  norm at most 1 (Chaudhuri, Monteleoni, Sarwate 2011, Section 2.1 and Algorithm 2).
- Objective perturbation spends part of the model's epsilon on a slack term: diffprivlib's LogisticRegression uses
  epsilon_p = epsilon - 2 ln(1 + 0.25 q C), where q is data_norm (sqrt(data_norm^2 + 1) with fit_intercept), and
  when epsilon_p <= 0 it falls back to epsilon / 2 with extra regularisation. Its defaults (C = 1.0,
  fit_intercept true) often leave little of a small epsilon. To keep the model useful: scale every feature with its
  public range so the largest row norm is exactly 1 (q = 1). Always pass fit_intercept=False. If an intercept is
  needed, add it as a public constant column INSIDE the norm-1 scaling, so that every row's norm, constant included,
  is at most 1 (with fit_intercept true diffprivlib uses q = sqrt(data_norm^2 + 1), above 1, where its slack is
  charged for q rather than q^2). Choose C so the slack stays well below the model's epsilon; give the
  model release most of the budget when the counts beside it are over many rows; and write C, fit_intercept,
  data_norm, n_features and n_train in the release (Chaudhuri, Monteleoni, Sarwate 2011, Algorithm 2 and Theorem
  9; diffprivlib 0.6.6 documentation, models.LogisticRegression). A data_norm below the largest public row norm makes
  the framework clip rows silently: rescale the rows or raise data_norm.
- A bounded final statistic (a rate, accuracy, error or difference) released with its own noise needs the noise
  scale sensitivity / epsilon to be far below its range; release the counts or sums under it instead and derive it
  by post-processing (Dwork & Roth 2014, Proposition 2.1).
- Linear regression: noisy sufficient statistics (X^T X and X^T y) from standard releases with public bounds on the
  features and the target, then a solve (Dwork & Roth 2014, Proposition 2.1). A noisy X^T X can be singular or not
  positive definite, so solving with it needs a public ridge term (a fixed lambda times the identity, chosen without
  looking at the data) added before the solve (Dwork & Roth 2014, Proposition 2.1: the ridge is post-processing).
- Linear regression in a framework: diffprivlib's LinearRegression with public bounds_X and bounds_y is an
  alternative to noisy sufficient statistics (diffprivlib 0.6.6 documentation, models.LinearRegression: the
  functional mechanism, its reference [ZZX12], 2012).
- Framework choice per release: every release uses the requested framework unless that framework has no mechanism
  for it. OpenDP has mechanisms for counts, histograms over a public category set, bounded sums, means, quantiles,
  and Laplace or Gaussian noise on vectors; diffprivlib has counts, histograms and means in its tools, and models.
  OpenDP has no logistic regression, so such a release may go to diffprivlib or NumPy; any other exception needs a
  stated reason in sensitivity_reason (OpenDP 0.16 documentation, API reference; diffprivlib 0.6.6 documentation,
  tools and models).
- With no framework requested, every release uses NumPy: plan the simplest well-tested mechanism for each release
  (Laplace on a count, sum or histogram; the exponential mechanism for a selection) and add the epsilons by basic
  sequential composition; do not plan an accounting framework of your own (Dwork & Roth 2014, Theorems 3.6 and
  3.16).
- Budget: the epsilons of all releases add up under basic sequential composition, and their sum must be at most the
  budget; parallel composition over disjoint subsets is not used here (Dwork & Roth 2014, Theorem 3.16).
- Usefulness: Laplace noise has standard deviation sqrt(2) * sensitivity / epsilon; compare it with the size of the
  value it is added to and move budget to the releases where it is largest (Dwork & Roth 2014, Definition 3.2,
  variance 2b^2).
