# Engaging evaluation

Load `gcc/14.3.0` and `miniforge/24.3.0-0` before building or submitting. Workers inherit this environment; do not rebuild while evaluations run.

The allocation requests one thread per core. Workers clear `SLURM_THREADS_PER_CORE` before `srun` because reapplying that constraint at step creation can prevent launch on Engaging. CPU binding and physical-core validation remain enabled. Step creation fails after 60 seconds instead of consuming the allocation time limit.

An allocation startup message does not mean the benchmark started. Look for `Worker started`, placement, and `Results` messages. Partial data lives under `<evaluation-id>/<experiment>/<family>/.attempts/`. Settings and raw files appear first; samples append after each measurement group, not during individual solver calls. A successful attempt is renamed to its published input directory with `summary.csv`.

The older Engaging sweep launcher requires the legacy simulator sources, which are absent from this checkout. Its launch scripts remain supported, but this checkout cannot run that sweep end to end.
