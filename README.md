# 3D N-body simulator

Simulate gravity in three dimensions and compare solvers on the same initial conditions.

## Simulation and distribution sweep

The C23 simulator in `src/` provides direct, Barnes–Hut, and FMM forces
with Plummer softening, plus global and per-particle leapfrog timesteps.
With OpenMP, large tree builds summarize independent subtrees in parallel.
Parents combine child moments in octant order. Run the fixed-timestep sweep
on the checked-in scenario catalog:

```sh
make
make test
bench/run_distributions.sh --list
SAMPLES=3 WARMUPS=1 STEPS=2 THREADS="1 4" bench/run_distributions.sh \
  gen-scenario/inputs/pbbs_cube/n256.txt
```

With no input arguments, the sweep runs all 98 catalog states. It starts
each solver from the saved positions and velocities and uses the same
softening length (`EPS=0.002` by default). See
[the scenario catalog guide](gen-scenario/README.md) for settings and outputs.
`make build/simulate` builds the scenario study. Run
`./build/simulate spiral_merger/n4096` from the repository root to produce
snapshots and error diagnostics in `output/spiral_merger/n4096/`.

For force-evaluation comparisons with REBOUND and ExaFMM-t, see the
[external benchmark setup](gen-scenario/README.md#compare-with-rebound-and-exafmm-t).

The sections below document historical C17 tools that require a checkout containing `legacy/`.

## Run a simulation

You need Python 3.8+, Make, and a C17 toolchain with OpenMP support.
Run this from the root of a Git checkout to build the simulator and time a two-body orbit.

```sh
python3 bench/run.py timing tests/data/two_body.txt \
  --solver n2 --dt 0.01 --steps 100 --samples 3
```

- **Initial conditions.** Use `tests/data/two_body.txt` for the orbit or supply your own saved state. To use a checked-in catalog state or generate a uniform or clustered system, see the [scenario guide](gen-scenario/README.md).
- **Duration.** The example advances 100 steps of 0.01 time units each. Each of the three timing samples starts from the same input.
- **Integrator.** Leapfrog is the default. Use `--integrator euler` for forward Euler, which uses the input accelerations for its first velocity update.

| `--solver` | How it computes gravity |
| --- | --- |
| `n2` (default) | Evaluates every pair directly. Use it as the numerical reference. |
| `serial-barnes-hut` | Approximates distant groups of bodies using a serial tree walk. |
| `parallel-barnes-hut` | Runs independent tree walks for individual bodies in parallel. |
| `grouped-barnes-hut` | Shares one tree walk among nearby target bodies and processes groups in parallel. |
| `fmm` | Uses fourth-order fast multipole expansions for distant interactions. |

For Barnes–Hut, `--theta` defaults to `0.5`. Smaller values generally improve accuracy by evaluating more interactions in detail.

## Read the results

Open the directory printed after `Results:` to find the files from the two-body run.

| Result | Where to find it |
| --- | --- |
| Timing | The terminal reports the mean ± sample standard deviation in milliseconds per step. `timing-summary.csv` records both in seconds per step. |
| Final state | `0001-two_body/timing/final.txt` contains the state after step 100. The first line is the body count. Each remaining row lists mass, position, velocity, and acceleration in the order `w x y z vx vy vz ax ay az`. |

### Report final-state distribution errors

Pass a completed timing run with `--compare-n2` data, or a solver sweep with a direct
reference, to `python3 figures/plot.py RUN_DIRECTORY`. Alongside the timing plots,
the script writes a CSV with one Kolmogorov–Smirnov distance `D` for each final
position and acceleration component (`x`, `y`, `z`, `ax`, `ay`, `az`).
Each distance is the largest gap between the two empirical cumulative fractions,
using all particles with equal weight.

`figures/distribution-errors.csv` gives one `ks_distance` per component and
identifies the source states. For solver sweeps, the CSV is named
`solver-sweep-distribution-errors.csv` or `parallel-sweep-distribution-errors.csv`
and includes each approximate solver configuration with a direct reference.
To print the six distances and write the CSV for a single pair, run the following
command with Python's standard library.

```sh
python3 figures/plot.py --compare-states ACTUAL_FINAL.txt DIRECT_FINAL.txt \
    --state-labels "Barnes–Hut" "Direct"
```

## Evaluate scaling and force accuracy

Build the two C23/OpenMP drivers once from the repository root. On a cluster,
load a compiler that supports `-std=c23` and its OpenMP runtime before building
and submitting. Workers inherit the submission environment. Keep that build
fixed until its jobs finish.

```sh
make OPENMP=1 build/distribution_bench build/nbody_force
python3 bench/evaluate.py list force
python3 bench/evaluate.py list scaling
python3 bench/evaluate.py run force pbbs_cube/n10000 --data results/evaluation/local
```

Each job runs one saved input. Both experiments use cube and Plummer inputs,
softening 0.002, and the same 64-step direct reference at `dt=0.001`. They
compare forces at the initial and direct final positions. The larger snapshot
90th-percentile relative acceleration error determines eligibility at 1% and
0.1%. BH settings are also matched to within ±10% of FMM's measured error.
Each eight-thread pilot uses one warmup and three measured repetitions.

- `force` sweeps BH opening angles at 10,000 bodies, including up to four
  measured midpoint refinements per target. Selection uses initial-snapshot
  force latency. Each plotted setting gets three warmups and ten fresh force
  calls on each snapshot. Timing includes the driver's tree build.
- `scaling` covers 1,024 through 100,000 bodies. It selects by eight-thread
  trajectory time, then times the frozen settings with one warmup and five
  fresh trajectories on 1, 4, 8, and 16 threads up to the available physical
  cores. Both experiments require at least eight physical cores for the pilot.

Submit either section, all twelve jobs, or one input. The launcher prints job
IDs and accepts `--partition NAME` and `--time LIMIT`. Adjust the wall time
for the largest direct runs. Submit from the root of the shared checkout.

```sh
bash bench/submit_evaluation.sh all --data results/evaluation/paper
# Alternatively, submit one section or one input to a fresh data root.
bash bench/submit_evaluation.sh scaling --data results/evaluation/repeat --time 24:00:00
sbatch --cpus-per-task=8 bench/evaluate.sbatch force pbbs_plummer/n10000 --data results/evaluation/check
```

A slice creates `ROOT/EXPERIMENT/FAMILY/nN/`. Its `settings.json` records the
command, input, build, host, and effective settings. Its `samples.csv` records
whole-call seconds and identifies the workload and phase. Under `raw/` it
retains the input, direct references, acceleration vectors from the last force
repetition at each setting and snapshot, final states, driver logs, and the
six component KS distances for approximate trajectories. Paths in the CSVs
are relative to the slice. Percentiles are fractions. A zero direct acceleration
gets its absolute error in `zero-direct.csv` beside the vectors.

The runner writes `summary.csv` last. Measurement rows give timing units, mean,
sample SD, and errors. Selection rows link the frozen settings to each budget
or FMM match. An unsuccessful job retains its raw outputs. Rerun into a fresh
data root to preserve earlier runs.

Render from the saved `settings.json` and `summary.csv` files with Matplotlib.
The plotter reports missing inputs and can render either section independently.

```sh
python3 figures/plot.py --evaluation results/evaluation/paper
python3 figures/plot.py --evaluation results/evaluation/paper --only force
python3 figures/plot.py --evaluation results/evaluation/paper --only scaling
```

The 600-dpi outputs are `figures/evaluation-force.png` and
`figures/evaluation-scaling.png`. The force figure uses initial-snapshot
milliseconds per call. The scaling figure uses milliseconds per step and
speedup relative to the same setting at one thread.

## Run the Engaging scaling benchmark

From the repository root on the shared filesystem, generate a 1,000-body scenario
and submit it to Engaging. Each job takes one saved scenario.

```sh
scenario=gen-scenario/inputs/generated/instance-n1000-seed42.txt
python3 gen-scenario/gen_uniform_scenario.py --n 1000 --L 10 \
  --w-min 1 --w-max 100 --v-max 3 --a-max 2 --seed 42 --output "$scenario"
sbatch bench/engaging.sbatch --input "$scenario"
```

Preparation archives the supplied file and its optional `.source.json` sidecar,
builds one GCC/OpenMP binary, and submits the worker array and merge job.
At up to 10,000 bodies one worker runs all selected solvers. Larger inputs
use one worker per solver. Each scaling curve runs on one node, in
ascending thread count. The teams are 1, 4, 8 and 16, with the 1-thread direct
case skipped at 50k and the 1- and 4-thread direct cases skipped at 100k.
Each point uses one warmup and three measured 20-step leapfrog trajectories.

Workers request exclusive EPYC 9474F nodes on `mit_normal`, with up to four
workers running concurrently as resources permit. Each timed step requests a
compact allocation on physical cores, local memory and the performance CPU
governor. Workers verify the CPU model, single-socket affinity and effective
OpenMP team sizes. The governor is a request to the site. Check the observed
governors in `task-<index>.json`. Exclusive jobs can consume the full 96-core
base allowance on one node. For more concurrency under that allowance,
`NBODY_SHARED_NODES=1 sbatch bench/engaging.sbatch --input "$scenario"` requests only the cores
needed per worker. Jobs on shared nodes can contend for cache and memory bandwidth.
[Engaging node inventory](https://orcd-docs.mit.edu/running-jobs/available-resources/) ·
[Partition limits](https://orcd-docs.mit.edu/running-jobs/overview/)

Pass workload options after the script name, for example
`sbatch bench/engaging.sbatch --input "$scenario" --samples 10 --steps 40`. The preparation log
`slurm-nbody-prepare-<jobid>.out` prints the result path and both downstream job
IDs. The merge runs after all workers finish and checks every expected task. On
success, `parallel-sweep.csv` contains all timings and comparisons to the
smallest eligible `n2` team for each size. For timing-only solver selections,
the reference fields are empty. Check the run's `status.json`, the per-task
status files, and `worker-<arrayid>_<index>.out` for failures.

Use `python3 bench/compare_solvers.py --input "$scenario"` for a local
solver sweep or `python3 bench/compare_rebound.py --smoke --input "$scenario"`
for a short REBOUND comparison. Each reads the body count from the archived file.

## Contribute to a solver

To add a compatibility solver, declare its descriptor in [solver.h](legacy/solver.h) and register it in [solver.c](legacy/solver.c).

Add a behavioral regression case in [test_solver.c](tests/test_solver.c) and run `make test`. For an approximate solver, add `--compare-n2` to the timing command to measure final-state differences. To compare runtime, time `n2` separately with the same input, integrator, timestep, and step count. See the [repository guidelines](AGENTS.md) for contribution conventions.
