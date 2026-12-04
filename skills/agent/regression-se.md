---
name: regression-se
description: Standard errors, p-values, R², variances and tests in a DP output come only from noisy sufficient statistics plus public facts.
---
1. List every printed DP value that is a standard error, p-value, confidence interval, R², variance or test
   statistic (Dwork & Roth 2014, Definition 2.4: every released value must come from the mechanism).
2. Compute it only from noisy sufficient statistics (noisy X'X, X'y, y'y, counts) and public facts (the public n,
   the public bounds): post-processing of DP outputs is free (Dwork & Roth 2014, Proposition 2.1).
3. Never use exact residuals, the exact X'X, the exact y, the exact total sum of squares or exact group variances
   in a DP value: each one leaks (Dwork & Roth 2014, Proposition 2.1 covers only functions of the noisy outputs).
4. Clamp every feature and the outcome to public bounds before forming the statistics. Noising X'X, X'y and y'y is
   one vector release whose L1 sensitivity comes from those bounds (Dwork & Roth 2014, sec 3.3; see
   vector-releases).
5. Prefer the retrieved noisy-sufficient-statistics skeleton in the documentation context: adapt its columns and
   bounds, keep its noise-aware standard errors (Dwork & Roth 2014, Proposition 2.1).
6. A noisy X'X that is not positive definite gets a fixed public ridge or a pseudo-inverse, never one chosen from
   the exact data (Dwork & Roth 2014, Proposition 2.1).
Check: call check_privacy (rule raw_release).
