# Reproduction guide

Everything runs on an ordinary computer. No GPU, paid service or quantum account is needed.

## Hardware used

2 CPU cores, 7.8 GiB RAM, Linux x86-64, Python 3.13. The largest simulation has 18 qubits, whose statevector takes 4 MiB. 4 GB of RAM is a comfortable minimum, although only the machine above was tested.

## Steps

```bash
uv sync --locked --extra api
uv run pytest -m "not notebook"                 # under a minute
uv run qopti run configs/*.yaml                 # all 13 experiments, about 40 minutes on 2 cores
uv run python scripts/execute_notebooks.py      # 10 notebooks, about a minute
uv run python scripts/build_report.py           # reports/results.md and figures
```

To run one experiment: `uv run qopti run configs/04_noise.yaml --workers 2`. The summed experiment times are in `reports/results.md`.

`scripts/train_transfer_angles.py` rebuilds the transferred angles in about 20 seconds. You only need it if you change the training set.

## What should match

* **Identical on the same platform:** instances, objectives, ratios, probabilities and evaluation counts. The number of workers does not matter.
* **Different:** `runtime_s` and `cpu_time_s`.
* **Possibly different on another CPU or BLAS:** last digits of floating-point values. These can steer an optimizer to a slightly different result.

`*.manifest.json` records the configuration, package versions, hardware and a hash of the package source for each experiment. A different source hash means that the results came from different code.

## Data

`datasets/*.json` holds every instance with its ID, a hash of its content. `qopti.problems.problem_from_dict` rebuilds an instance and refuses data that does not match its hash. Instances are generated from the seeds in `configs/`. No external dataset is used.
