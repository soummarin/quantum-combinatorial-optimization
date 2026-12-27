# Mathematical formulations

All energies are minimized. `tests/test_formulations.py` checks everything on this page by enumerating every bitstring of small instances.

## QUBO and Ising

A QUBO is an upper-triangular matrix `Q` and a constant:

$$E(x) = c + \sum_i Q_{ii}x_i + \sum_{i<j}Q_{ij}x_ix_j,\qquad x\in\{0,1\}^n$$

With $x_i=(1-z_i)/2$, so that $|0\rangle$ has $z=+1$ and encodes $x=0$:

$$J_{ij}=\tfrac14Q_{ij},\quad h_i=-\tfrac12Q_{ii}-\tfrac14\sum_{j\neq i}Q_{ij},\quad c'=c+\tfrac12\sum_iQ_{ii}+\tfrac14\sum_{i<j}Q_{ij}$$

Bit $i$ of a basis-state index is $x_i$ (little-endian), which is Qiskit's qubit order.

## Max-Cut

$$\max_x\ \sum_{(i,j)\in E}w_{ij}(x_i+x_j-2x_ix_j),\qquad w_{ij}\ge0$$

The QUBO is the negated objective: $Q_{ii}=-\sum_jw_{ij}$ and $Q_{ij}=2w_{ij}$. No constraints, $n$ qubits. Negative weights are rejected because the optimum could then be zero and the ratio undefined.

## Graph coloring

$x_{vc}=1$ if vertex $v$ has color $c$. In fixed-$k$ (decision) mode:

$$A\sum_v\Big(1-\sum_cx_{vc}\Big)^2+A\sum_{(u,v)\in E}\sum_cx_{uc}x_{vc}$$

Minimizing the number of colors adds $y_c$ for "color $c$ is used":

$$+\sum_cy_c+A\sum_{v,c}x_{vc}(1-y_c)$$

This costs $nk$ or $(n+1)k$ qubits. The encoding is wasteful in two ways: only $k^n$ of $2^{nk}$ bitstrings assign one color per vertex, and permuting colors gives $k!$ equivalent solutions.

## Traveling salesperson

City 0 is fixed at position 0. $x_{it}=1$ if city $i$ is visited at position $t$, for $i,t\in\{1..n-1\}$:

$$\sum_iD_{0i}x_{i,1}+\sum_iD_{i0}x_{i,n-1}+\sum_{t=1}^{n-2}\sum_{i\ne j}D_{ij}x_{it}x_{j,t+1}+A\sum_i\Big(1-\sum_tx_{it}\Big)^2+A\sum_t\Big(1-\sum_ix_{it}\Big)^2$$

This costs $(n-1)^2$ qubits, of whose $2^{(n-1)^2}$ states only $(n-1)!$ are tours.

## Job-shop scheduling

$x_{ot}=1$ if operation $o$ starts at time $t$. With horizon $T$, $o$ can only start in $[\text{head}(o),\,T-\text{tail}(o)]$. All other variables are removed before the QUBO is built. The terms are:

* $A(1-\sum_tx_{ot})^2$ for each operation;
* $A\,x_{ot}x_{o't'}$ for every pair of starts that breaks job order or overlaps on a machine.

**Objective.** Makespan is a maximum, which is not quadratic. With $J$ jobs and a lower bound $LB$, the last operation of a job finishing at $C>LB$ costs $(J+1)^{C-LB-1}$.

*Why this is valid.* A schedule of makespan $M>LB$ costs at least $(J+1)^{M-LB-1}$. Any schedule of makespan at most $M-1$ costs at most $J(J+1)^{M-LB-2}$, which is strictly less. Minimizing the surrogate therefore minimizes the makespan. The weights grow exponentially with $T-LB$, so this only suits tight horizons.

$T$ defaults to the makespan of the best dispatching rule, so a feasible schedule always exists.

## Penalties

**Claim.** If the objective is non-negative on all bitstrings, every violated constraint adds at least $A$, and $A$ exceeds the energy of some feasible point, then every ground state is feasible and optimal.

*Proof.* An infeasible state has energy at least $A$, which is more than that feasible point, so it is not a ground state. On feasible states the penalties vanish and the energy equals the objective. ∎

| Problem | Default $A$ |
|---|---|
| Coloring, min colors | $k+1$ |
| Coloring, fixed $k$ | $1$ (the penalty is the objective) |
| TSP | heuristic tour length $+1$ |
| Job shop | surrogate cost of the worst schedule within $T$, $+1$ |

`calibrate_penalty` finds the smallest valid multiple by bisection. Validity is monotone in $A$: raising it leaves feasible energies unchanged and can only raise infeasible ones.
