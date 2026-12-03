---
name: dp-models
description: diffprivlib objective-perturbation models: rows scaled to norm 1 with a public constant column, data_norm=1.0, fit_intercept=False, C from choose_c, exact keywords, no random_state.
---
1. For diffprivlib LogisticRegression (objective perturbation), scale every row to L2 norm at most 1 with public
   constants only: divide each column by its public maximum absolute value, add a public constant column for the
   intercept, and divide the whole row by the square root of the column count (Chaudhuri, Monteleoni, Sarwate
   2011, sec 2 assumes a row norm of at most 1).
2. Pass data_norm=1.0 and fit_intercept=False. With fit_intercept=True the library adds an unscaled column, so the
   row norm q is above 1 and the slack term under-charges; q = 1 keeps the accounting exact (Chaudhuri,
   Monteleoni, Sarwate 2011, Theorem 9; diffprivlib 0.6.6 docs).
3. Set C from the tool choose_c(eps_model), not the default 1.0: the slack 2 ln(1 + 0.25 C) is taken from the
   model's epsilon (Chaudhuri, Monteleoni, Sarwate 2011, Algorithm 2).
4. diffprivlib LinearRegression takes bounds_X and bounds_y from the public ranges instead (diffprivlib 0.6.6
   docs).
5. Spell every keyword exactly (epsilon, data_norm, C, fit_intercept, bounds_X, bounds_y): the models accept
   **unused_args, so a misspelt keyword is silently dropped and the norm is taken from the data (diffprivlib 0.6.6
   docs). Run lint.
6. No random_state on a DP model or mechanism: a fixed seed makes the noise known (Dwork & Roth 2014,
   Definition 2.4).
7. Accuracy or rates of the model on private test rows are further releases: noise and charge them (Dwork & Roth
   2014, Theorem 3.16).
Check: call check_privacy (rules nonprivate_model, missing_bounds) and lint.
