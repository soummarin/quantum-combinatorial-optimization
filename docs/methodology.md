# Research methodology

**Question.** Under which problem structures, instance sizes, and noise conditions can QAOA provide competitive solution quality compared with established classical optimization methods?

## Rules of comparison

1. Every method solves the same instances, identified by a content hash.
2. Every method is scored by the original objective, never by a QUBO energy.
3. Ratios use proven optima. The one exception, large classical Max-Cut, is labelled "best known".
4. Infeasible results get no objective. They count in the feasibility rate and are never dropped.
5. A failed run aborts its experiment. Nothing is skipped silently.
6. Simulated quantum results are always labelled as simulations.

## Metrics

**Approximation ratio.** Always at most 1: value/optimum when maximizing, optimum/value when minimizing. Some papers use the reciprocal for minimization.

**Expected ratio.** $(E_{max}-\langle E\rangle)/(E_{max}-E_{min})$ over the QUBO spectrum. For Max-Cut it equals $\langle C\rangle/C^*$, the mean quality of one sample. For penalty encodings it depends on the penalty and is *not* an approximation ratio, so constrained problems are judged by feasible-sample share and optimum probability.

**Best-sample ratio.** Best feasible sample over the optimum. On small instances this saturates at 1 for any sampler, including uniform guessing, so it is never used alone.

**Optimum probability** is compared with the uniform probability of the same instance.

**Runtime** covers optimization and final sampling. Quantum runtimes are classical simulation times and say nothing about hardware.

## Statistics

* The unit of replication is the instance. Seeds are averaged first.
* Intervals are 95% percentile bootstraps over instances, with 5000 resamples.
* Tests are two-sided paired Wilcoxon signed-rank tests with Holm correction within each table.
* No significance is claimed without a test.

## Randomness

Generators, solvers and circuits use explicit seeds. QAOA streams also depend on the instance hash. With run seeds alone, all instances would share the same random starting angles and would not be independent replicates. An early version had this flaw. It was found during analysis of the adaptive study, fixed, and every experiment was run again. Only results from the corrected code are in the repository.

## Adaptive study protocol

* Tuning and test instances are disjoint, which the code enforces.
* The tuned comparator is chosen on tuning instances and scored on test instances.
* The default configuration (`p=3 ramp COBYLA`) and the four primary comparators were fixed before the first run.
* The ablation without transferred angles was added after seeing first results. It is exploratory.
* The offline cost of tuning and of training transfer angles is not in the budget.

## Experiments

Each file in `configs/` states its own objective, assumptions and limitations. The runner refuses files that omit them.
