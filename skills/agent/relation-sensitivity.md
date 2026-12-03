---
name: relation-sensitivity
description: Sensitivity from the task's neighbour relation; clamp to public bounds; domains and levels from the public metadata; no constant seed on any noise.
---
1. Take the neighbour relation from the task text (the state shows it), never from habit (Dwork & Roth 2014,
   sec 2.3).
2. Under replace-one: a count 1, a histogram 2 (one row leaves a cell and joins another), a sum of values clamped
   to [a, b] b - a, a mean over all public n rows (b - a)/n. Under add/remove: a count 1, a histogram 1, a sum
   max(|a|, |b|). Ask the tool sensitivity (Dwork & Roth 2014, sec 3.3).
3. OpenDP with a symmetric distance: one replaced row is d_in = 2 (one removed plus one added); pass it to map and
   binary_search_param (OpenDP docs, dataset metrics).
4. If one individual contributes up to k rows or cells, cap it at k and multiply the sensitivity by k (Dwork & Roth
   2014, sec 3.3).
5. Clamp every value to its public bounds before any sum or mean. Bounds come from the task text or the public
   metadata, never from the data's min, max, std or quantiles (Dwork & Roth 2014, sec 3.3).
6. Category domains and one-hot levels come from the public metadata, in its order, including empty cells; never
   from unique(), value_counts() or get_dummies on private data: one person can change them (Dwork & Roth 2014,
   Definition 2.4).
7. No constant seed on any noise: no np.random.seed, default_rng(42) or random_state on a DP mechanism (Dwork &
   Roth 2014, Definition 2.4).
Check: call check_privacy (rules add_remove_calibration, private_bounds, seeded_noise).
