# Benchmarks

| Workflow | Command from the repository root |
| --- | --- |
| Fixed-step solver timings | Build with `make build/distribution_bench`, then run `bench/run_distributions.sh [INPUT.txt ...]`. |
| Compare with REBOUND and ExaFMM-t | Build the optional adapters, then run `python3 bench/compare_external.py INPUT.txt`. See the [external comparison instructions](../gen-scenario/README.md). |
| Compare timestep policies with REBOUND at 1% position error | See [Matched-accuracy REBOUND trajectories](#matched-accuracy-rebound-trajectories). |
| Submit the main evaluation | Build with `make OPENMP=1 build/distribution_bench build/nbody_force`, then run `bash bench/submit_evaluation.sh all`. Use `comparison`, `force`, or `distribution` to select one experiment. |
| Submit timestep experiments | Run `bash bench/submit_timesteps.sh` with a selection from the examples below. |

The Python runners share state parsing, distribution metrics, and result writers in `common.py`.

## Matched-accuracy REBOUND trajectories

Each eight-core job runs three Barnes–Hut trajectories on the same input and host.
REBOUND uses its native leapfrog. NBodySim runs both GLOBAL and PER_PARTICLE.
All three advance to physical time 1 with Plummer softening 0.002. The accuracy
budget is RMS final position difference from fine-step Direct divided by the
initial half-mass radius, at most 0.01.

On Engaging, build once from the repository root before submitting.

```sh
module load gcc/14.3.0 miniforge/24.3.0-0
git submodule update --init third_party/rebound
make -B -C third_party/rebound CC=gcc OPENMP=1
make CC=gcc OPENMP=1 build/timestep_bench build/rebound_force
sbatch bench/rebound.sbatch   # Cube and Plummer at 4,096 and 10,000 bodies
```

To submit one size, pass `--array=0-1` for 4,096 bodies or `--array=2-3` for 10,000.
Both references and the comparison run within the same allocation. To run a
single input directly or collect completed rows as CSV:

```sh
python3 bench/rebound.py run pbbs_cube/n4096
python3 bench/rebound.py summary
```

By default the runner looks for published timestep endpoints in
`results/timesteps/*/input/`. Pass `--archive PATH` to select a single
fingerprinted timestep directory. Missing 8,192- or 16,384-step Direct
endpoints are computed and cached separately. An RMS change above 0.001
stops the job before timing. Both endpoint paths, hashes, and the observed
change are in `reference.json`.

Starting steps and angles come from the saved Cube and Plummer studies.
A passing pilot tries one coarser step. A miss tries up to two finer steps,
then half the opening angle. Each method advances its fastest qualifying
pilot to one warmup and three measured repetitions in rotating order.
Timing covers initial force setup and integration, excluding file I/O and
snapshot diagnostics. The summary reports median seconds and maximum
measured error as a fraction. A method missing every pilot reports its
closest pilot error and an empty final time. A speedup above one means
NBodySim was faster than REBOUND at the shared budget.

Each completed input under `results/rebound-matched/` contains `samples.csv`
and `summary.json`. Pass `--data DIR` to the worker or summary for a separate
run. The array script forwards both worker options. Retries reuse references
and restart interrupted timing rounds together on the new host.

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
```

Use a catalog identifier including the seed where applicable, such as `synthetic_clusters/n10000_seed42`. The table includes saved states from 1,024 through 100,000 bodies. Pass `--data DIR`, `--partition NAME`, or `--time HH:MM:SS` to any submission. Dry runs preview the requested work and skip previously published inputs without querying Slurm. Live submissions also skip queued jobs. Repeating a command resumes the saved reference run and individual repetitions. A single reference integration must fit its allocation. Large Direct runs can require extending the time limit.

Each measurement integrates the same input to physical time 1 with softening 0.002. Global steps are 1/128, 1/256, and 1/512. Per-particle runs use step accuracies 0.01, 0.02, and 0.04. The timer is the study's integration interval in seconds. It includes timestep scheduling, force updates, and tree work within the interval. Initial force preparation, diagnostics at the snapshots, and output are outside it. One warmup and three measured repetitions on eight physical cores use fresh processes and rotating order.

For each input, the runner times one fixed Direct trajectory of 16,384 steps and saves its endpoint at physical time 1. It times all six settings for each of Direct, Barnes–Hut, and FMM. Each sample records its final RMS position difference from that direct endpoint in units of the initial half-mass radius. The summary also reports the 99th-percentile particle difference and the RMS difference for the inner 10% by initial radius. For each solver and policy, the fastest setting is selected by median runtime across all three step settings.

Each timestep sample also records `position_ks_x`, `position_ks_y`, and `position_ks_z`.
Each value is the largest absolute gap between the sample and reference empirical
CDFs on that axis, counting particles equally. `position_ks_max` is the largest
of the three. These distances are integer multiples of `1/N` and are written at
full floating-point precision. The setting summary reports the largest
`position_ks_max` across measured repetitions.

FMM uses an opening angle of 0.5. Barnes–Hut uses the tested angle whose worst-snapshot 90th-percentile force difference from Direct is closest to FMM's, measured at the initial and reference endpoints. When that comparison is undefined, Barnes–Hut uses 0.5.

Open the printed directory under `results/timesteps/`. Each completed `input/FAMILY/STATE/` contains the endpoint in `ref-16384.txt`, its integration timing in `ref-16384.json`, the individual timed trajectories in `samples.csv`, and all 18 setting summaries in `summary.json`. The summary includes `reference_steps` and `reference_seconds`. The directory also retains force calibration, per-round checkpoints, and build/host settings. Only a published summary is eligible for plotting. The timestep jobs can be submitted independently of the other Engaging evaluations.
