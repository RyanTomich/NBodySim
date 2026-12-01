# Repository Guidelines

## Project Context

The project compares exact and approximate gravity solvers using kick-drift-kick
leapfrog by default, with forward Euler available explicitly. `n2` is the direct numerical reference;
Barnes–Hut trades accuracy for speed through theta. FMM uses fourth-order
expansions. Solver speed depends on body count and spatial distribution: approximate
solvers need not beat `n2` on small inputs. Evaluate numerical differences and
runtime together using the same saved initial state, timestep, and step count.

The implementation is C17 with OpenMP enabled by default for leapfrog body
updates, triangular `n2` pair evaluation, particle- and leaf-parallel Barnes–Hut
evaluation, and recursive FMM target tasks. OpenMP builds require compiler
and runtime support. Serial builds need only the math library.
Building requires Make and a C compiler; generation and benchmarking
use Python 3.8+ and its standard library. See `README.md` for usage and
`docs/architecture.mmd` and `docs/infrastructure.mmd` for architecture diagrams.

## Project Structure & Module Organization

The C23 simulator in `src/` implements direct gravity, Barnes–Hut, and FMM
with Plummer softening and global or per-particle leapfrog timesteps.
`forces.c` owns the tree and force kernels, `integrate.c` advances the
simulation, and `online.c` tracks integration error. `study.c` runs the
scenario study and `benchmark.c` drives the fixed-step distribution sweep
through `bench/run_distributions.sh`. Use inputs from the scenario catalog.

The compatibility implementation in `legacy/` is C17 and provides an
`n2` O(n²) gravity solver, three Barnes–Hut variants, and FMM. The detailed
solver and integration contracts below describe that implementation.

- `legacy/nbody.h` defines public state views and the simulation interface;
  `legacy/leapfrog.c` implements kick-drift-kick leapfrog and `legacy/euler.c` implements forward Euler.
- `legacy/state.c` owns private storage and constructs borrowed array views.
- `legacy/solver.*` defines the shared preparation, destruction, and metadata interface.
  Backend descriptors live in `legacy/solver.h`. Keep the simulation storage layout in
  `legacy/state.h`; executables access state through the views in `legacy/nbody.h`.
- `legacy/gravity.c` and `legacy/gravity.h` provide shared direct gravity interactions and source-range accumulation.
  `legacy/serial_barnes_hut.c` and `legacy/grouped_barnes_hut.c` own their private
  monopoles and leaf traversal helpers. `legacy/parallel_barnes_hut.c` owns its
  single-particle-leaf tree, summary tasks, and independent target walks.
- `legacy/n2.c` implements the all-pairs solver, including reusable private OpenMP
  acceleration buffers. Only this backend calls `n2_accelerations_serial`.
  Tree solvers report errors if their bounds or summaries are unrepresentable.
- `legacy/io.*` handles instance files.
- `legacy/octree.c` builds the bounded octree used by serial and grouped Barnes–Hut and FMM.
  Grouped Barnes–Hut validates every leaf member before reusing topology and refreshes
  all numerical summaries each call. Reuse is automatic; rebuilding occurs only
  when topology is unavailable or membership validation fails. Serial Barnes–Hut
  and FMM rebuild each call.
- `legacy/fmm.c` owns the private expansion types and translation helper;
  `legacy/generated/` contains the order-four tables and arithmetic.
- `legacy/main.c` parses CLI arguments and prepares the selected solver.
- `tests/test_main.c` runs the public state and solver contract tests in
  `tests/test_state.c` and `tests/test_solver.c`; `tests/test_cli.sh` checks CLI
  behavior, and `tests/test_bench.sh` checks benchmark resets and failure handling.
- `bench/driver.c` measures simulation calls and reports backend settings;
  `bench/run.py` orchestrates timing, optional `--compare-n2` comparisons, and saved results.
- `figures/plot.py` is the single figure-generation entry point. It accepts saved
  data paths, applies the shared paper style, and writes all figures as 600-dpi PNGs
  directly to `figures/`. Add new figure types there; do not add plotting scripts
  under `bench/` or `results/`. Keep raw experiment data in `results/`.
- `tests/data/` holds regression fixtures. Scenario preparation tools live in
  `gen-scenario/`. Its tracked `inputs/` contains saved states and their
  provenance. Keep locally generated inputs in ignored `inputs/generated/`
  and persistent benchmark artifacts in ignored `results/`.

The Makefile automatically discovers C sources directly under `legacy/` and `tests/`.

## Editing Workflow

Inspect `git status --short` and the relevant source before editing. The working
tree may contain ongoing changes; preserve unrelated edits and existing results.
Keep changes in the owning module listed above, retain public/private header
boundaries, and follow the architecture constraints below. Update README examples
when command-line behavior changes.

Add behavioral regression coverage for numerical or interface changes, run
`make test`, and inspect the diff for unintended changes. For benchmark runner
or driver changes, also run the end-to-end smoke benchmark below and inspect its
saved artifacts. Run benchmark invocations sequentially: each rebuilds the shared
`build/` executables. Avoid source edits while a benchmark is running.

## Build, Test, and Development Commands

Run commands from the repository root:

```sh
make                 # Build both simulators and their benchmark drivers
make test            # Build and run unit, CLI, and benchmark-driver tests
make clean           # Remove build/; preserve results/
./build/app tests/data/two_body.txt 0.01 100 > build/final.txt
```

The application accepts `[--solver NAME] [--integrator leapfrog|euler] [--theta VALUE] INPUT DT STEPS`
and writes the final state to stdout. Use `n2`, `serial-barnes-hut`,
`parallel-barnes-hut`, `grouped-barnes-hut`, or `fmm`. Theta defaults to 0.5 for Barnes–Hut runs;
explicit theta requires Barnes–Hut and must be finite and nonnegative.
FMM uses fourth-order expansions. The benchmark runner accepts the same solver options.
Use a different output filename from the input. Override compiler settings with
commands such as `make CC=clang`; clean before changing compiler flags.
All targets use `-O3 -g -fno-omit-frame-pointer`, with fast-math disabled and
assertions enabled. Link-time optimization (`-flto`) defaults to `LTO=1` for
every target and requires compiler/linker support; failures do not silently
disable it. Use `make LTO=0` for a non-LTO build, cleaning before switching
settings. `make print-config` reports the selected LTO setting and flags.
`OPENMP=1` is the default. Override `OMPFLAGS` and `OMPLIBS` to change the
OpenMP compiler and linker flags. Use `make OPENMP=0` for a serial build, which omits the
particle-parallel backend and runs grouped Barnes–Hut with one worker.
Clean before changing OpenMP settings. Set `OMP_NUM_THREADS` before solver
creation: prepared `n2` and grouped Barnes–Hut solvers reserve that maximum worker count.
Grouped Barnes–Hut uses one count-element source buffer per worker. With multiple workers
and at least two bodies, `n2` uses three count-element double arrays per worker
(approximately `24 × N × T` bytes), evaluates each unordered pair once into
private arrays, then combines participating workers in ascending index order.
Smaller runtime teams are safe; single-thread execution uses the original serial
kernel. Parallel `n2` changes summation order, so compare thread counts with
numerical tolerances rather than bitwise equality. A prepared solver must not be
called concurrently. FMM reads the current thread setting on each evaluation.
With at least 1,024 bodies and multiple workers, one team handles recursive
tasks for disjoint target subtrees and target-body ranges in oversized leaves.
The task grain is the body count divided by four times the actual team size,
rounded up with a minimum of 64. Visit source children in octant order and
join target tasks before returning success or failure from a split.
Tree construction and validation, serial and grouped Barnes–Hut aggregation,
and FMM upward/downward passes stay serial. Leapfrog uses static parallel loops for
half-kick/drift and final half-kick, with implicit synchronization before and after the single force call
outside those regions. Preserve that ordering and benchmark complete simulation
time: the two parallel-region launches per step can cost more than they save on
small inputs.
For parallel integration or force changes, run clean serial and OpenMP
`make test` builds and run the OpenMP unit executable with both one and four threads.
Benchmark runs force a rebuild and inherit `LTO` from the environment; prefix
the runner command with `LTO=0` for a non-LTO comparison.

For a clean verification of the current working tree, run
`make clean && make && make test`. This checks the actual uncommitted code as well
as committed code. Require a clean compilation and all three test groups to pass;
a previous successful run does not verify later edits.

## Running Benchmarks and Finding Results

Run from the repository root using Python 3.8+ and a checkout with a valid Git
commit. Use the timing runner so only the selected integrator call is measured.
State/workspace allocation, parsing, reset, validation, and output stay outside
the measured call. Both integrators run without allocation or conversion.

```sh
scenario=gen-scenario/inputs/generated/instance-n1000-seed42.txt
python3 gen-scenario/gen_uniform_scenario.py --n 1000 --L 10 \
    --w-min 1 --w-max 100 --v-max 3 --a-max 2 --seed 42 --output "$scenario"

# Quick end-to-end check of every solver, including saved reference comparisons.
for solver in n2 serial-barnes-hut parallel-barnes-hut grouped-barnes-hut fmm; do
    python3 bench/run.py timing "$scenario" \
        --dt 0.0001 --steps 10 --samples 3 --warmups 1 \
        --solver "$solver" --compare-n2 || break
done

# Timing: macOS or Linux; mean and sample variance of time per step over 30 runs.
python3 bench/run.py timing gen-scenario/inputs/generated/*.txt --dt 0.0001 --steps 10 --samples 30
```

The three-sample run verifies the workflow, not a reliable performance ranking.
Use more samples and enough steps for performance studies. Select Barnes–Hut
settings with `--solver grouped-barnes-hut --theta 0.5`, or select FMM with
`--solver fmm`.

`--dt` and `--steps` are required and positive; `dt` must be finite.
Timing defaults to 10 samples (minimum 2);
the runner defaults to `--warmups 1`; state resets before each call.
Only `timing` is supported. Use `--results-dir PATH` to change the parent directory.

Measure the entire simulation call. Keep `samples.csv` as raw whole-run seconds;
normalize each sample by `--steps` only for summaries and plotting (never by
`dt`). Summary CSVs record solver, theta and order (blank when inapplicable), steps, dt, samples, `mean_seconds_per_step`,
`variance_seconds_per_step_squared`, and `stddev_seconds_per_step`. Timing and
reference status records identify the integrator, force evaluation count, steps, and dt.
Leapfrog's initial force evaluation remains inside the measured call, giving
`steps + 1` evaluations for nonempty calls. Euler performs `steps` evaluations.
Approximate runs also record effective tree
settings and available diagnostics, whose totals span warmups and samples. Terminal output and runtime plots use ms/step;
standard deviations describe variation across whole-run averages, not individual
steps. The plotter skips older runs without recorded step counts with an
explanation; preserve those files unchanged.

The printed result path is `results/<short-hash>_<UTC-timestamp>_timing/`.
Each run retains `bench` and combined `build.stdout.log`. Each input gets a
numbered directory, such as `0001-1000/`, containing `input.txt` and a timing folder:

| Mode folder | Main output files |
| --- | --- |
| `timing/` | `samples.csv`, `summary.csv`; aggregate `timing-summary.csv` at the run root |

Read `timing/status.json` and error logs before reporting success. Setup or
build failures produce root `error.txt`. With `--compare-n2`, also check
`reference/status.json`, `timing/error-status.json`, and `timing/error.csv`.
Comparison success means the metrics were computed successfully; no accuracy
threshold is imposed. Metrics describe final trajectory differences, including
accumulated drift, rather than force error at identical positions.

Check that raw sample counts match `--samples`, summaries normalize by steps,
and saved final states are finite. `stderr.log` may contain normal solver
configuration and diagnostic records; inspect its contents rather than treating
every nonempty log as an error. Preserve prior runs; do not recreate
source snapshots, manifests, hash files, or command journals. The directory hash
identifies HEAD; the saved binary also includes any uncommitted code changes.

The [quickstart](README.md#read-the-results) shows where to find timing and final state for a two-body run.

## Coding Style & Naming Conventions

Use four-space indentation, function opening braces on a separate line, and
control-flow opening braces on the same line. Use `snake_case` for functions and
variables, `PascalCase` for typedefs, and uppercase header guards. Keep private
helpers `static` and read-only callback parameters `const`.

No formatter or linter is configured. Compile cleanly with the existing
`-std=c17 -Wall -Wextra -Wpedantic` flags. Prefer straightforward loops and small
modules over additional abstractions.

## Architecture Constraints

Keep gravity separate from the simulation loop. `AccelerationSolver` fills three
disjoint acceleration arrays without modifying input or allocating. Prepare the
solver once through `solver_create`, reuse it for the same body count, then call
`solver_destroy`. All configuration defaults and validation belong to the backend.
Preserve leapfrog ordering: recompute initial acceleration on every nonempty,
positive-step invocation, then half-kick, drift, evaluate forces, and half-kick.
Preserve forward Euler ordering: advance position using the old velocity, advance
velocity using the stored acceleration, then evaluate forces at the new positions.
Both integrators use the private state refresh helper to publish accelerations
only after a successful solver call. The callback and integrators return NULL
on success or a static error message on failure. On error, reset the simulation
before reuse because positions and velocities may have advanced. Callbacks depend on
current masses and positions, not half-step velocities or previous accelerations.
On success, returned velocities are full-step values; returned accelerations match final
positions. Empty or zero-step calls leave state untouched and invoke no solver.
Leapfrog is second-order for smooth forces; do not promise exact energy
conservation or symplectic behavior for approximate tree forces. Preserve the
instance format: body count followed by `w x y z vx vy vz ax ay az` rows.
`Simulation` is opaque and owns thirteen contiguous count-element arrays. Create
it with `simulation_create`, initialize the ten state arrays through its mutable
view, and release it with `simulation_destroy`. Reacquire borrowed views after
integration; acceleration buffers swap. The benchmark driver resets logical state through public views.
Validate input and allocation sizes at boundaries; `simulate_with_solver` trusts
storage, positive finite timestep, and callback contracts. Tests use an independent scalar Newtonian reference. Preserve optimized kernel arithmetic and
iteration order when changing interfaces.

## Testing Guidelines

Use standard C `assert` and name test functions `test_<behavior>`. Register new
tests in the appropriate `test_state()` or `test_solver()` suite; register new
suites in `tests/test_main.c`. Application sources except `legacy/main.c` are
linked automatically. Tests and fixtures must use public headers and views.
Prefer table-driven behavioral cases and an independent numerical reference; do
not assert private layouts, tree structure, pointer swaps, or traversal counts. Add regression tests for numerical or interface changes
and run `make test`. No coverage percentage is configured. Check update order,
callback consistency, malformed input, and saved-state round-tripping when relevant.

## Generating Additional Test Cases

Use the checked-in states in `gen-scenario/inputs/` directly, or generate
random inputs with `gen-scenario/gen_uniform_scenario.py`. The optional
`gen-scenario/prepare.py` script rebuilds the catalog from completed studies.
Both use Python 3's standard library. Run from the repository root.

```sh
python3 gen-scenario/gen_uniform_scenario.py --n 1000 --L 10 \
  --w-min 1 --w-max 100 --v-max 3 --a-max 2 \
  --seed 42

# Use the generated file directly with the application or benchmark runner.
make
./build/app gen-scenario/inputs/generated/instance-n1000-seed42.txt 0.0001 10 > build/generated-final.txt
python3 bench/run.py timing gen-scenario/inputs/generated/instance-n1000-seed42.txt \
  --dt 0.0001 --steps 10 --samples 3
```

Adjust the body count, bounds, and seed for the case being investigated. Keep
generated benchmark files in `gen-scenario/inputs/generated/`. Place only intentional regression
fixtures in `tests/data/`. The default output is
`gen-scenario/inputs/generated/instance-n<N>-seed<SEED>.txt`, relative to the repository. Override
it with `--output PATH`; missing parent directories are created. Record the arguments and seed to reproduce failures, and reuse
the same saved files across implementations for timing comparisons. The output
path is overwritten, so choose distinct filenames for cases you want to retain.

The generator verifies record counts, finite values, bounds, vector magnitudes,
and unique positions before reporting success. Its header contains only `n`, so
the file works directly with the simulator and benchmark runner. `--seed`
controls generation without adding seed metadata to the file.

Use `--w-min > 0` for the gravity simulator; signed property bounds are supported
by the generator but rejected by the current C reader. Random acceleration fields
test I/O round-tripping, but positive-step calls recompute them from gravity.
Generator verification establishes input
validity; check simulation correctness on small instances against a trusted
direct O(n²) implementation before using larger instances for timing.

## Commit & Pull Request Guidelines

Use concise, imperative subjects describing one focused change. PRs should
explain the resulting behavior, relevant numerical or interface implications,
and commands used for validation. Link related issues when applicable and update
README examples when usage changes.
