# Benchmarks

| Workflow | Command from the repository root |
| --- | --- |
| Fixed-step solver timings | Build with `make build/distribution_bench`, then run `bench/run_distributions.sh [INPUT.txt ...]`. |
| Compare with REBOUND and ExaFMM-t | Build the optional adapters, then run `python3 bench/compare_external.py INPUT.txt`. See the [external comparison instructions](../gen-scenario/README.md). |
| Submit the main evaluation | Build with `make OPENMP=1 build/distribution_bench build/nbody_force`, then run `bash bench/submit_evaluation.sh all`. Use `comparison`, `force`, or `distribution` to select one experiment. |
| Submit timestep experiments | Run `bash bench/submit_timesteps.sh` with a selection from the examples below. |

The Python runners share state parsing, distribution metrics, and result writers in `common.py`.

## Engaging evaluation

Load `gcc/14.3.0` and `miniforge/24.3.0-0` before building or submitting. Workers inherit this environment; do not rebuild while evaluations run.

The allocation requests one thread per core. Workers clear `SLURM_THREADS_PER_CORE` before `srun` because reapplying that constraint at step creation can prevent launch on Engaging. CPU binding and physical-core validation remain enabled. Step creation fails after 60 seconds instead of consuming the allocation time limit.

An allocation startup message does not mean the benchmark started. Look for `Worker started`, placement, and `Results` messages. Partial data lives under `<evaluation-id>/<experiment>/<family>/.attempts/`. Settings and raw files appear first; samples append after each measurement group, not during individual solver calls. A successful attempt is renamed to its published input directory with `summary.csv`.

Evaluation retries reuse completed measurement groups in `.attempts/nN-resume/`.
Each group has an atomic `complete.json` with samples, an output checksum, and
host information. Only the interrupted group reruns, including its warmups;
the aggregate CSVs are reconstructed without duplicate samples. Numerical
settings and repetition counts are unchanged. Cross-host timing ratios are
left blank and marked in the summary's `timing_warning` column.

For the five missing 100,000-body comparisons, submit only the `comparison`
inventory entries ending in `/n100000`, skipping completed inputs and active
job names. Use `sbatch --partition=mit_preemptable --requeue --cpus-per-task=16
--mem=4G --time=12:00:00` with `bench/evaluate.sbatch comparison INPUT --data
results/evaluation --expect-id ID`. Compute `ID` using `python3 bench/evaluate.py
id` after edits, and keep the scripts, inputs, and existing binaries unchanged
until all five jobs finish. Requeue recovers completed groups after preemption;
timeouts require resubmission. Prior fingerprint directories remain untouched.

Force screening evaluates each setting once on each snapshot. For each force accuracy target, final timing includes the fastest eligible Barnes–Hut angle and the runner-up when its pilot time is within 10% of the fastest. Direct, FMM, and the combined set of finalist angles each receive one warmup and three measured force evaluations per snapshot. Final distribution trajectories also use one warmup and three measurements.

## Dynamic timesteps

From the repository root on Engaging, build the two OpenMP binaries once. Each submission prints the fingerprinted results directory and the Slurm job IDs.

```sh
module load gcc/14.3.0 miniforge/24.3.0-0
make CC=gcc OPENMP=1 build/timestep_bench build/nbody_force

# Preview or submit one eight-core input. Each input runs all three solvers.
bash bench/submit_timesteps.sh input pbbs_plummer/n4096 --dry-run
bash bench/submit_timesteps.sh input pbbs_plummer/n4096

# Submit the Plummer and cube 4,096-body inputs, or the full catalog table.
bash bench/submit_timesteps.sh pilot
bash bench/submit_timesteps.sh table

# Request one scaling curve or all eligible inputs at 4,096, 10,000 and 100,000.
bash bench/submit_timesteps.sh scaling pbbs_plummer/n4096
bash bench/submit_timesteps.sh scaling --all
```

Use a catalog identifier including the seed where applicable, such as `synthetic_clusters/n10000_seed42`. The table includes saved states from 1,024 through 100,000 bodies. Pass `--data DIR`, `--partition NAME`, or `--time HH:MM:SS` to any submission. Dry runs preview the requested work and skip previously published inputs without querying Slurm. Live submissions also skip queued jobs. Scaling automatically submits or waits for the corresponding eight-core selection. Repeating a command resumes finished reference refinements and individual repetitions. A single reference integration must fit its allocation. Large Direct runs can require extending the time limit.

Each measurement integrates the same input to physical time 1 with softening 0.002. Global steps are 1/128, 1/256, and 1/512. Per-particle runs use step accuracies 0.01, 0.02, and 0.04. The timer is the study's integration interval in seconds. It includes timestep scheduling, force updates, and tree work within the interval. Initial force preparation, diagnostics at the snapshots, and output are outside it. One warmup and five measured repetitions use fresh processes and rotating order.

The runner halves the fixed Direct reference step from 1/1,024 through at most 1/16,384. Two successive endpoints must agree to 0.01% of the initial half-mass radius in particle RMS position. On the initial and refined final snapshots it matches the worst 90th-percentile Barnes–Hut force error to FMM's at theta 0.5, within 10%. Each solver keeps its tree settings throughout. Settings qualify when every measured endpoint's RMS position error is at most 0.1% of the initial half-mass radius. Select by median integration seconds. The inner 10% by initial radius and the 99th-percentile particle error provide additional diagnostics.

Open the printed directory under `results/timesteps/`. Each completed `input/FAMILY/STATE/` contains `summary.json`, reference states, force calibration (when the reference converges), per-round measurements, and build/host settings. Each `scaling/FAMILY/STATE/` rechecks qualifying settings on 1, 4, 8, and 16 physical cores in the same allocation. Its raw rounds are grouped by hostname so a requeue can resume on the same node or start a new curve. Only a published summary is eligible for plotting. The timestep jobs can be submitted independently of the other Engaging evaluations.
