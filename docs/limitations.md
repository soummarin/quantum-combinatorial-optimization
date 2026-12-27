# Limitations

## Scope of the evidence

* **No quantum hardware was used.** Every quantum result is a classical simulation. The hardware layer was tested only against a fake device.
* **Small instances.** QAOA was simulated on at most 18 qubits without noise and 8 with noise. Classical solvers handle all of these in milliseconds to seconds.
* **Synthetic instances** with non-negative weights. None was chosen to be classically hard.
* **Few instances in some studies.** The noise and mitigation studies use six graphs.

## Quantum side

* Depth is at most 5, with one mixer family. No constraint-preserving mixers, recursive QAOA or other variants.
* Noise is depolarizing plus independent readout flips. Relaxation, coherent errors, crosstalk and drift are missing, so real devices would do worse.
* Noisy runs assume all-to-all connectivity. The resource study counts routing overhead separately.
* Mitigation is evaluated under a noise model that matches its assumptions.
* Transferred angles are cheap at run time but cost offline training on graphs from the same families.

## Classical side

* Heuristics use fixed default parameters and Python implementations.
* CP-SAT uses a simple linearization for Max-Cut. Specialized solvers prove larger instances optimal.
* The SDP solution is not certified.

## Encodings

* TSP needs $(n-1)^2$ qubits and coloring $nk$. Job shop needs one qubit per operation and start time.
* The job-shop surrogate grows exponentially with the gap between horizon and lower bound.

## Statistics

* Fitted exponents cover 6 to 18 vertices. They are not asymptotic claims.
* The adaptive ablation without transferred angles is exploratory.
* Differences are reported as significant only where a paired test is shown.

## Software

* The API has no authentication, no schema migrations and runs one lab job at a time.
* The container images were not built in the development environment, because its network blocked the image registries. `docker compose config` accepts the Compose file. The CI workflow builds and starts the stack, but it has not run yet.
