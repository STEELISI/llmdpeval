---
name: group-means
description: A mean, rate, share or difference of means over a subgroup (its size is private): noise each group's clamped sum and count, divide afterwards.
---
1. Find every mean, rate, share or difference of means over a subgroup (a filter, mask or groupby). The
   subgroup's size is private, so no sensitivity such as 1/n, 2/n or (b - a)/n holds for it: one person can move
   the mean of a small group by the whole range (Dwork & Roth 2014, sec 3.3). Only a mean over all rows with a
   public n may use (b - a)/n.
2. Clamp the value to its public bounds [a, b] before any sum (Dwork & Roth 2014, sec 3.3).
3. For each group g, release a noisy sum of value * (group == g) and a noisy count of (group == g), both over the
   FULL-LENGTH arrays. Never pass a subgroup array to a mechanism, a framework mean or a sized domain: its length is
   private (Dwork & Roth 2014, sec 3.3).
4. Sensitivities, each mechanism call a separate release: a masked count 1 and a masked sum max(b, 0) - min(a, 0),
   under either relation; or release all groups' counts as one histogram (replace-one: 2) (Dwork & Roth 2014,
   sec 3.3).
5. Divide the noisy sum by the noisy count (clamped to at least 1) and take differences afterwards: post-processing
   costs no budget (Dwork & Roth 2014, Proposition 2.1).
6. Every sum and every count is charged: add their epsilons. Groups do not compose in parallel under replace-one,
   since a row can move between groups (Dwork & Roth 2014, Theorem 3.16).
Check: call check_privacy (rules private_denominator, group_size_public).
