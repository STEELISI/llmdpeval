# Skill: write the DP code from the checked plan

Goal: a program that prints the true values and the DP values side by side, where the DP path uses only the plan's
public facts and spends exactly the plan's budget.

## Workflow
1. Keep the original. Run the existing analysis as given; its values are the `true_original_*` values.
2. Make your own true path: the same preprocessing, model and steps as your DP version, without noise; its values
   are the `true_own_*` values (equal to the original when you kept the analysis).
3. Write the DP path release by release, as the plan says: public bounds and domains, clamping, the mechanism, the
   sensitivity and the epsilon of each release; then derive the requested outputs by post-processing.
4. Print each output labelled (original, own, DP), the epsilon of each release and the total, and end with the one
   JSON line the task asks for.

## Rules
- Use the framework's own mechanisms, and read each release's epsilon from the framework where it reports one
  (OpenDP's measurement.map(d_in)); do not hand-roll noise when a framework is named. If the named framework has no
  mechanism for one of the releases, use diffprivlib or NumPy for that release only, and the named framework for the
  others (OpenDP 0.16 documentation, measurements and privacy maps; diffprivlib 0.6.6 documentation, models and
  tools).
- With no framework named, every release uses NumPy noise: Laplace scale = sensitivity / epsilon from the plan (Dwork & Roth
  2014, Definition 3.3 and Theorem 3.6). Keep it simple: one noise draw per release with the plan's scale, and the
  epsilons added up in one line; do not write an accounting framework, budget classes or a mechanism library of
  your own (Dwork & Roth 2014, Theorem 3.16).
- Clamp or encode with the public bounds and domains from the plan before the mechanism, never with values computed
  from the data (Dwork & Roth 2014, Section 3.4, remark after Definition 3.4).
- Clamp the summed value to the plan's bounds (after any scaling), or clamp the raw value to its public range first
  and then scale (Dwork & Roth 2014, Definition 3.1).
- Derived outputs (ratios, rates, predictions, test statistics) are computed from DP releases and public facts only
  (Dwork & Roth 2014, Proposition 2.1, post-processing).
- Keep the plan's epsilon split unless an open utility issue says to move epsilon between releases; the total must
  never exceed the budget. Use the noisy values as released: Laplace noise has mean 0, so a noisy count or sum
  is unbiased; clip or round it only where an output must lie in a range, and never in a way that biases the
  statistic the conclusion rests on (clipping many small noisy counts at 0 shifts their total upward) (Dwork & Roth
  2014, Definition 3.3 and Proposition 2.1).
- Standard errors and p-values on DP outputs must add the DP noise variance to the sampling variance (Dwork & Roth
  2014, Definition 3.2: Laplace variance 2b^2).
- Noise-aware testing over many noisy cells: test only the cells whose noisy count clears a public threshold set
  from the noise scale (for example a few times b, fixed before looking at any value), and correct for multiple
  testing over the cells actually tested, so the correction stays meaningful; selecting by the noisy counts is
  post-processing (Dwork & Roth 2014, Proposition 2.1 and Definition 3.2).
- Objective-perturbation models: pass the plan's C and data_norm to the model, and scale the features as the plan
  says before fitting. Always pass fit_intercept=False. If an intercept is needed, add it as a public constant column
  INSIDE the norm-1 scaling, so that every row's norm, constant included, is at most 1 (diffprivlib 0.6.6
  documentation, models.LogisticRegression; Chaudhuri, Monteleoni, Sarwate 2011, Section 2.1).
- The epsilons spent must add up to at most the budget, as the plan's composition says (Dwork & Roth 2014,
  Theorem 3.16).
- Do not fix a random seed for the DP noise: a known seed makes the noise predictable (Dwork & Roth 2014,
  Definition 2.4, probability over the mechanism's coins).
