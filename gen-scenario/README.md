# Create a scenario

From the repository root, generate a seeded uniform cube with 1,000 bodies
and pass its saved state to a local solver sweep after running `make`.

```sh
python3 gen-scenario/gen_uniform_scenario.py --n 1000 --L 10 \
  --w-min 1 --w-max 100 --v-max 3 --a-max 0 --seed 42
bench/run_distributions.sh gen-scenario/inputs/generated/instance-n1000-seed42.txt
```

Use `--distribution clusters` for eight Gaussian clusters. The corresponding
filename is `instance-clusters-n1000-seed42.txt`. Use `--output PATH` to
choose a different destination.

## Scenario catalog

Every checkout includes 98 saved initial states across 14 families in
`gen-scenario/inputs/`. Use a state directly from the repository root.

```sh
bench/run_distributions.sh gen-scenario/inputs/synthetic_disk/n2048_seed42.txt
```

To run a single Barnes–Hut study through time 1 with 128 global steps per
unit time, pass the catalog identifier to the simulator. The run writes its
snapshot and CSV files under `output/pbbs_cube/n256/`.

```sh
make build/simulate
build/simulate pbbs_cube/n256 1 bh global 128
```

| Family (`inputs/` subfolder) | Body counts | States | Origin |
| --- | --- | ---: | --- |
| `pbbs_cube`, `pbbs_shell`, `pbbs_plummer`, `pbbs_ball`, `pbbs_kuzmin` | 256, 1024, 4096, 10000, 50000, 100000 | 30 | Native PBBS distributions with equal masses and total mass 1. |
| `synthetic_uniform`, `synthetic_clusters`, `synthetic_core_halo`, `synthetic_disk`, `synthetic_filament`, `synthetic_close_pairs`, `synthetic_unequal_masses` | 256, 2048, 10000 | 63 | Seeds 42, 43, and 44 at each size. Each cold start has zero velocity, total mass 1, and initial RMS radius 1. |
| `galaxy_merger` | 256, 1024, 4096, 10000 | 4 | Original GalaxyMerger-derived, pre-relaxed two-disk setup. |
| `spiral_merger` | 4096 | 1 | Revised live bulge, disk, and halo model with seeded spiral arms. The original movie used Plummer-softened gravity with `G=1` and `epsilon=0.06`. |

Each input starts with the body count, followed by one row per body in the
order `mass x y z vx vy vz ax ay az`. Each state has a sibling `.source.json`
file. For example, the synthetic disk at 2048 bodies with seed 42 produces
`inputs/synthetic_disk/n2048_seed42.txt` and `n2048_seed42.source.json`.
Families without a seed in the filename use names such as `pbbs_cube/n256.txt`.

## Benchmark the catalog

Build `make build/distribution_bench` with a C23 compiler, then run
`bench/run_distributions.sh` from the repository root. Use `--list` to see
the selected inputs or pass one or more state files to benchmark a subset.
Use `make OPENMP=0 build/distribution_bench` for a serial build.

| Variable | Default |
| --- | --- |
| `THREADS` | `1`; use a space-separated list for an OpenMP thread sweep |
| `DT`, `STEPS` | `1e-5`, `10` fixed leapfrog steps per sample |
| `SAMPLES`, `WARMUPS` | `30`, `3` |
| `THETA`, `EPS` | `0.3` Barnes–Hut opening threshold, `0.002` shared Plummer softening length |
| `OUTPUT_DIR` | A new directory under `results/distribution-suite/` |

Each run saves the executable, inputs, build settings, timing samples, final
states, and logs. The summary reports mean and sample standard deviation in
ms/step, speedup against direct gravity at the same thread budget, and final
position and velocity RMS differences. Timing includes initial force
evaluation, integration, and any tree rebuilds. Input parsing, sample resets,
diagnostic reference forces, and output are outside the measured interval.
The FMM kernel uses its built-in expansion.

## Rebuild the catalog from saved studies (optional)

If you have the original study results, you can rebuild a separate copy of
the catalog and compare it with the checked-in files.

```sh
python3 gen-scenario/prepare.py --output gen-scenario/inputs/rebuilt
```

By default, the script reads the repository-distribution study, two synthetic
studies, and the revised spiral-merger movie study. Use `--repository-study`,
`--synthetic-studies`, and `--spiral-study` for alternate source directories,
or `--output` to choose the destination. The 50,000- and 100,000-body PBBS
states were generated separately from the same PBBS revision, with the flags
recorded in their provenance files. The default destination is `inputs/`
under `gen-scenario/`.

Before copying, the script checks body counts, finite state values, positive
masses, and unique positions. It preserves the source bytes and refuses to
overwrite a locally modified input. Git tracks the catalog and ignores other
directories under `inputs/`, including `generated/` and `rebuilt/`.

## Compare with REBOUND and ExaFMM-t

`bench/compare_external.py` uses the same saved positions and masses for
NBodySim and [REBOUND](https://github.com/hannorein/rebound) direct and
Barnes–Hut gravity, and for NBodySim FMM and
[ExaFMM-t](https://github.com/exafmm/exafmm-t) Laplace FMM. It measures a force
evaluation from a fresh tree. Direct gravity and Barnes–Hut use the same
Plummer softening in NBodySim and REBOUND, with `--eps 0.002` by default.
The FMM pair uses unsoftened gravity to match ExaFMM-t's Laplace kernel.
Use `--eps 0` to run all comparisons unsoftened. The timed
region includes tree and interaction-list setup. ExaFMM invariant matrix
precomputation, input parsing, and output are outside the timed region.
NBodySim also computes jerk and potential in this pass.

Use local source checkouts, an OpenMP build of REBOUND exposing
`reb_simulation_update_acceleration`, FFTW3, and BLAS/LAPACK. For example,
on x86 Linux with GCC and system FFTW3 and BLAS/LAPACK development packages:

```sh
make -C /path/to/rebound OPENMP=1
make -B external-force-benchmark \
  REBOUND_DIR=/path/to/rebound EXAFMM_DIR=/path/to/exafmm-t \
  EXAFMM_CPPFLAGS=-msse3
python3 bench/compare_external.py gen-scenario/inputs/pbbs_cube/n4096.txt \
  --rebound-dir /path/to/rebound --exafmm-dir /path/to/exafmm-t \
  --threads 4 --samples 5 --theta 0.3 --order 6
```

On Apple Silicon, build REBOUND with Clang's libomp flags. ExaFMM-t uses
x86 SSE intrinsics, so use a local SSE2NEON checkout and the repository's
compatibility header. Link FFTW3 and Accelerate. For Homebrew libomp and FFTW3:

```sh
make -C /path/to/rebound OPENMP=1 \
  OPT='-O3 -Xclang -fopenmp -isystem /opt/homebrew/opt/libomp/include' \
  LIB='-L/opt/homebrew/opt/libomp/lib -lomp'
make -B external-force-benchmark \
  REBOUND_DIR=/path/to/rebound EXAFMM_DIR=/path/to/exafmm-t \
  EXAFMM_CPPFLAGS='-I/opt/homebrew/opt/fftw/include -Ibench/comparison/arm-sse -isystem /path/to/sse2neon -include sse2neon.h -D__SSE__=1' \
  EXAFMM_LIBS='-L/opt/homebrew/opt/fftw/lib -lfftw3 -framework Accelerate'
```

Each run writes a fresh `results/external-force-ks-*/` or
`results/external-trajectory-ks-*/` directory. Each measured repetition saves
its timing, parameters, output, reference filename, and distribution metrics
in the method's samples CSV. Each repetition starts a fresh driver process. The summary gives mean and standard deviation of
runtime and the largest measured value of each metric. Force rows report
`acceleration_ks_ax`, `acceleration_ks_ay`, `acceleration_ks_az`, and
`acceleration_ks_max` against NBodySim Direct at the same softening. Each
particle counts equally in the empirical CDFs. The separate Direct-versus-Direct
agreement check requires relative L2 acceleration error at most 1e-10.
Compare runtimes alongside errors. A shared Barnes–Hut theta can yield
different accuracy across implementations, and ExaFMM's order is independently
configurable. Start with smaller inputs when including the quadratic direct
reference.

For total runtime over complete trajectories, add `--steps` and `--dt`:

```sh
python3 bench/compare_external.py gen-scenario/inputs/pbbs_cube/n4096.txt \
  --steps 256 --dt 0.00025 --threads 4 --samples 3 \
  --rebound-dir /path/to/rebound --exafmm-dir /path/to/exafmm-t
```

REBOUND runs its native drift–kick–drift leapfrog. The ExaFMM-t adapter
uses kick–drift–kick leapfrog with ExaFMM-t's upstream force code at every
kick evaluation. NBodySim exercises its normal fixed-step integrator and
tree reuse. The elapsed times cover the complete integration call, including
initial force setup where applicable, all tree work, and ExaFMM-t's one-time
matrix precomputation. File I/O for the saved input and final state is
outside timing. The report records `position_ks_x`, `position_ks_y`,
`position_ks_z`, and `position_ks_max` at the endpoint, with velocity RMS as a
secondary diagnostic. The Direct reference uses the same input, timestep,
step count, and softening. Both integration ordering and force
approximation can contribute to differences. If particles leave REBOUND's
default tree box during a longer trajectory, supply `--rebound-box-size`.
