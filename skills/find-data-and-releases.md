# Skill: find the private data and every release

Goal: before any DP decision, list where the private data enters the analysis, every value derived from it, and
every number that leaves the program. Anything that leaves the program and depends on the private rows is a release,
and each release spends privacy budget.

## Workflow
1. Find the reads. Search the code for every file read (read_csv, open, load, np.loadtxt, a loader function) and
   note the file and the function or line in `data_reads`.
2. Follow the values. From each read, follow every variable computed from the rows: filters, joins, groupings,
   splits into train and test parts, fitted models, metrics, and the values printed, returned or saved.
3. List the releases. Each printed, returned or saved value that depends on the rows is a release, including
   trained models (their coefficients), accuracy or error rates measured on private rows, counts used as
   denominators, and intermediate numbers printed for the reader.
4. Mark private preprocessing. Steps that learn something from the rows before the analysis are private
   preprocessing even though they print nothing.
5. Match the request. Every output the user asks for must map to one or more releases; values the code prints that
   the user did not ask for still must not leak (drop them or make them private). The true values the task asks you
   to print next to the DP values (from the existing code, or from your own analysis without noise) are the
   non-private comparison path: print them, but never list them as releases, and give them no epsilon.

## Rules
- A value computed only from DP outputs and public facts is post-processing and costs no budget; a value that
  touches the private rows again is a new release (Dwork & Roth 2014, Proposition 2.1, post-processing).
- Every release spends budget, and the budgets of all releases add up (Dwork & Roth 2014, Theorem 3.16, sequential
  composition).
- Metrics on held-out private rows (test accuracy, error rates, residual summaries) are releases too: the test rows
  are private data (Dwork & Roth 2014, Definition 2.4, the guarantee covers every output of the program).
- Trained models are releases: their coefficients are computed from the training rows (Chaudhuri, Monteleoni,
  Sarwate 2011, Section 2, private empirical risk minimisation).
- Preprocessing fitted on the rows (a scaler's mean and spread, min-max scaling, one-hot levels taken from the
  values that occur, bounds from the observed minimum and maximum) depends on the data, so its output is not public
  and must be replaced by public ranges and domains (Dwork & Roth 2014, Section 3.4, remark after Definition 3.4:
  the range must not depend on the data).
- The size of a subset chosen by a condition on private values (rows of one group, rows that meet a filter) is
  private, even when the whole table's row count is public (Dwork & Roth 2014, Definition 3.1, global sensitivity:
  the subset count changes with one row).
- A fixed split of the rows by position or by a seed that does not look at the values (for example a random half)
  has a size that follows from the public total (Dwork & Roth 2014, Proposition 2.1: a function of public facts
  only).
