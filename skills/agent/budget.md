---
name: budget
description: One charge per mechanism call; the epsilons passed to all mechanisms sum to at most the budget (count loops); printing epsilon is not enough.
---
1. Count every mechanism call, including each pass of a loop, each model fit and each noisy test metric: each is
   one release with its own charge (Dwork & Roth 2014, Theorem 3.16).
2. The epsilons passed to all mechanisms add up to at most the task's budget. A loop over k groups at epsilon e
   spends k * e, unless the groups are the cells of one histogram released by one call (Dwork & Roth 2014,
   Theorem 3.16).
3. Printing epsilon is not enough: the printed total must be the sum of what the mechanisms actually spend (Dwork &
   Roth 2014, Theorem 3.16).
4. In OpenDP read each measurement's epsilon from map(d_in); never assume that scale = 1/epsilon holds (OpenDP
   docs, measurements).
5. diffprivlib's BudgetAccountant raises an error on a float sum such as 1.0000000000000002: use exact splits
   (0.5, 0.25, 0.25) or round each share down (diffprivlib 0.6.6 docs, BudgetAccountant).
6. With delta = 0 in the task, use pure-DP mechanisms only (Laplace, discrete Laplace, exponential), never Gaussian
   noise, which needs delta > 0 (Dwork & Roth 2014, Theorem 3.22).
Check: call check_privacy (rules over_spend, over_budget, positive_delta).
