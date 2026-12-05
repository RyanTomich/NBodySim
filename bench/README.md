# Benchmarks

| Workflow | Command from the repository root |
| --- | --- |
| Fixed-step solver timings | Build with `make build/distribution_bench`, then run `bench/run_distributions.sh [INPUT.txt ...]`. |
| Compare with REBOUND and ExaFMM-t | Build the optional adapters, then run `python3 bench/compare_external.py INPUT.txt`. See the [external comparison instructions](../gen-scenario/README.md). |
| Compare runtime and position distributions with REBOUND | See [REBOUND trajectory sweep](#rebound-trajectory-sweep). |
| Compare stock ExaFMM-t with Plummer-softened NBodySim FMM | See the [ExaFMM-t trajectory sweep](#exafmm-t-trajectory-sweep). |
| Submit the main evaluation | Build with `make OPENMP=1 build/distribution_bench build/nbody_force`, then run `bash bench/submit_evaluation.sh all`. Use `comparison`, `force`, or `distribution` to select one experiment. |
| Submit timestep experiments | Run `bash bench/submit_timesteps.sh` with a selection from the examples below. |

The Python runners share state parsing, distribution metrics, and result writers in `common.py`.

## REBOUND trajectory sweep

Each job uses 4, 8, or 16 physical cores. It runs REBOUND Barnes–Hut with native
leapfrog and NBodySim Barnes–Hut with GLOBAL and PER_PARTICLE timesteps. All methods start from the
same saved input and advance to time 1 with Plummer softening 0.002. The
position KS distance on each axis is the largest difference between the two
empirical CDFs at any coordinate. Each particle counts equally.

| Array index | Input (4,096 bodies each) | Base global dt | Base per-particle eta | Base opening angle |
| --- | --- | --- | --- | --- |
| 0 | Plummer | 1/256 | 0.01 | 0.675 |
| 1 | Shell | 1/128 | 0.04 | 0.5875 |
| 2 | Kuzmin | 1/512 | 0.005 | 0.5 |
| 3 | Galaxy merger | 1/512 | 0.01 | 0.575 |
| 4 | Spiral merger | 1/128 | 0.02 | 0.5625 |

Each method runs 2, 1, 1/2, and 1/4 times its base dt or eta, at both the
base opening angle and half that angle. Each job runs one warmup immediately followed by one measured
trajectory for each configuration, in separate driver processes. The five
inputs at three core counts give 15 jobs, each with 24 warmups and 24 measured
trajectories (360 warmups and 360 measurements in total).
Timing covers initial force setup and integration. File I/O, snapshot
diagnostics, and KS calculations are outside the timer. REBOUND uses one tree
box throughout an input’s sweep. Its side length is eight times the largest
absolute coordinate in the initial state or the Direct endpoint.

On Engaging, build once from the repository root before submitting.

```sh
module load gcc/14.3.0 miniforge/24.3.0-0
git submodule update --init third_party/rebound
make -B -C third_party/rebound CC=gcc OPENMP=1
make CC=gcc OPENMP=1 build/timestep_bench build/rebound_force
bash bench/submit_rebound.sh   # Submit all 15 jobs
```

To submit individual distributions, use their array indices, for example
`bash bench/submit_rebound.sh --array=3,4` for the two mergers.
To submit just one core count, use `sbatch --cpus-per-task=4 bench/rebound.sbatch`.
Use the Python runner for a local sweep or a CSV summary of completed jobs.

```sh
python3 bench/rebound.py run pbbs_plummer/n4096 --threads 4
python3 bench/rebound.py summary
```

The reference is the NBodySim Direct fixed-step endpoint after 8,192 steps.
The runner checks published timestep endpoints under `results/timesteps/*/input/`
or a single archive supplied with `--archive PATH`. It computes and caches a
missing reference once per input and build, using the cores of the first job
to acquire the reference lock. All three core counts share it. `reference.json`
records the input and endpoint hashes, simulation settings, and endpoint path.

Each input under `results/rebound-distribution/` has `t4/`, `t8/`, and `t16/`
result directories. Each `samples.csv` holds all 48 timings with the core
count, phase, parameters, per-axis KS distances, their maximum, and paths to
the final positions. Each `summary.csv` shows the 24 measured trajectories
sorted by `position_ks_max`. The `summary` command collects these rows from
all completed input and core-count combinations. Compare the measured `seconds` for rows with similar KS values and
inspect the individual axes to see where distributions differ. `summary.json`
includes the grid and build metadata. Use `--data DIR` for a separate run.
Interrupted sweeps reuse the reference and restart timings on the new host.

## ExaFMM-t trajectory sweep

This job times the upstream ExaFMM-t Laplace FMM (unsoftened gravity) and
NBodySim FMM with its standard Plummer softening of 0.002. Both advance the
same saved positions, masses and velocities to time 1. The adapter runs
fixed-step kick–drift–kick with the stock ExaFMM-t force kernel. Its timer
includes tree construction and a fresh matrix precomputation per trajectory.

The five 4,096-body inputs, array indices and base dt and eta are listed
above. Each input runs on 4, 8 and 16 physical cores. At each of four scales
(2, 1, ½ and ¼ times the base timestep or eta), run ExaFMM-t with expansion
orders 4 and 6 and a leaf capacity of 400. Run NBodySim FMM at opening angle
0.5 with both global and per-particle timesteps. Each of the 16 configurations
gets **one warmup and one timed trajectory** in separate processes.

On x86 Linux, build the two binaries using an ExaFMM-t checkout, FFTW3,
BLAS/LAPACK and an OpenMP C/C++ toolchain. The tested upstream revision is
`ed6d0ecc3f72b43d4945bfa2c1f3cdd1b5a5dbaa`. For Apple Silicon, use the
ExaFMM compiler and library flags in the [external adapter build instructions](../gen-scenario/README.md#compare-with-rebound-and-exafmm-t).

```sh
make -B CC=gcc CXX=g++ OPENMP=1 build/timestep_bench build/exafmm_force \
    EXAFMM_DIR=/path/to/exafmm-t EXAFMM_CPPFLAGS=-msse3

# Four-core pilot on Plummer and galaxy merger
sbatch --array=0,3 --cpus-per-task=4 bench/exafmm.sbatch
# All five distributions at each core count, 20-minute allocation per job
bash bench/submit_exafmm.sh

# Local verification on a 256-body catalog input
python3 bench/exafmm.py run pbbs_plummer/n4096 --threads 4 --smoke
python3 bench/exafmm.py summary --smoke
```

Both solvers are scored by marginal endpoint position KS against the same
Plummer-softened NBodySim Direct trajectory. For ExaFMM-t this includes
the physical effect of the different force law as well as numerical error.
The job reuses a published timestep-study Direct endpoint of at least 8,192
steps with matching input hash, softening, horizon and coordinate frame.
If none is present, the first worker computes 8,192 steps. A lock shares the
reference across core counts. Smoke runs use a 1/32 fixed timestep, the
family's base eta and a minimum of 1,024 Direct steps.

Results are under `results/exafmm-distribution/plummer-0.002/`, with a separate
`smoke/` subtree. Each input and core count has `samples.csv`, endpoint
positions, `reference.json` and a measured-only `summary.csv`. For every
measured ExaFMM-t endpoint score, `matched.csv` gives the fastest measured
NBodySim configuration from each timestep policy that reaches that score.
An unmet target has empty NBodySim timing fields. Run
`python3 bench/exafmm.py summary` to combine these comparisons.
Completed warmup/measurement pairs can resume on the same host.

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
