# Algorithms

## QAOA

$$|\gamma,\beta\rangle=\prod_{l=1}^{p}e^{-i\beta_lB}\,e^{-i\gamma_lC/s}\,|\psi_0\rangle$$

| Choice | Value | Reason |
|---|---|---|
| Mixer | $B=-\sum X_i$ | $\lvert+\rangle^{\otimes n}$ is its ground state, so annealing-like angles are positive |
| Scale $s$ | $\sqrt{\frac1n\sum_i(h_i^2+\sum_jJ_{ij}^2)}$ | one angle range fits all degrees, weights and penalties |
| Aggregation | expectation, or CVaR over the best fraction $\alpha$ | CVaR: Barkoutsos et al. (2020) |

Qiskit's `qaoa_ansatz` uses $B=+\sum X_i$. The two agree with $\beta\to-\beta$, and a test checks it.

**Backends**

| Backend | Used for |
|---|---|
| `QaoaSimulator` (numpy) | ideal and finite-shot runs. The cost layer is an elementwise phase and the mixer a tensor product, which avoids gate-by-gate simulation |
| `AerBackend` (Aer `SamplerV2`) | noisy runs on the compiled circuit, by density matrix |
| `hardware.py` (Runtime `SamplerV2`) | optional; tested against a fake device only |

PennyLane was considered and left out. Its main benefit would be automatic differentiation, and shot-based hardware gradients would cost extra circuit runs that this benchmark charges for.

**Initial angles**

| Name | Description |
|---|---|
| `random` | uniform, uninformed |
| `ramp` | linear annealing schedule |
| `interp` | grow depth step by step, all paid from the same budget (Zhou et al., 2020) |
| `transfer` | angles trained once on 32 separate graphs by `scripts/train_transfer_angles.py` |

**Warm starts** (Egger et al., 2021) prepare qubit $i$ with $P(x_i=1)$ equal to a classical cut value clipped to $[\varepsilon,1-\varepsilon]$ and use the matching mixer. They are offered for Max-Cut only, because a penalty QUBO has no useful continuous relaxation.

**Optimizers**: COBYLA, Nelder-Mead, L-BFGS-B with finite differences, and SPSA. All run under one hard cap that counts every evaluation. The best observed point is returned. Under shot noise its observed value is optimistically biased, so the recorded quality is always recomputed.

**Decoding.** Samples are decoded without repair and checked against the original constraints. An infeasible sample has no objective value.

## Classical methods

| Method | Applies to | Notes |
|---|---|---|
| Enumeration | all | vectorized for Max-Cut, native states otherwise |
| Held-Karp | TSP | $O(2^nn^2)$ |
| CP-SAT | all | edge linearization, circuit and no-overlap constraints; one thread; deterministic work limit |
| Greedy | all | Max-Cut 1-flip local search, DSATUR, nearest neighbor + 2-opt, best of four dispatching rules |
| Simulated annealing | all | native moves, geometric cooling from sampled uphill steps, 4 restarts |
| Genetic algorithm | all | tournament of 3, problem-specific crossover, 2 elites |
| Goemans-Williamson | Max-Cut | low-rank SDP by coordinate descent, 100 hyperplanes |
| Random sampling | all | the floor any method must clear |

The SDP is solved without an optimality certificate, so the 0.878 guarantee is not claimed.

CP-SAT results are labelled *exact* only when the solver reports a proof. A run that hits its limit is labelled a heuristic result.

## Error mitigation

* **Readout inversion**: per-qubit confusion matrices from two calibration circuits.
* **Zero-noise extrapolation**: `cx` folding at scales 1, 3 and 5 with linear or quadratic extrapolation.

Both correct expectation values, not samples.

## Adaptive strategy

Successive halving over (depth, initialization, optimizer):

1. Draw as many arms as leave each about ten evaluations in the first rung.
2. Three rungs with 128, 512 and 2048 shots get a third of the budget each. Arms resume from their best angles and pay 1024 shots for a fresh score.
3. Keep the best third after each rung and return the winner.

The budget unit is the **layer-shot** (shots × depth). This recombines known ideas and is not presented as a new quantum algorithm.

## References

* E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014)
* A. Lucas, *Ising formulations of many NP problems*, Frontiers in Physics 2 (2014)
* M. Goemans, D. Williamson, *Improved approximation algorithms for maximum cut…*, J. ACM 42 (1995)
* P. Barkoutsos et al., *Improving Variational Quantum Optimization using CVaR*, Quantum 4 (2020)
* L. Zhou et al., *Quantum Approximate Optimization Algorithm: Performance, Mechanism…*, Phys. Rev. X 10 (2020)
* D. Egger, J. Mareček, S. Woerner, *Warm-starting quantum optimization*, Quantum 5 (2021)
* K. Jamieson, A. Talwalkar, *Non-stochastic Best Arm Identification and Hyperparameter Optimization*, AISTATS (2016)
