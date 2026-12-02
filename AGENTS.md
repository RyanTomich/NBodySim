# Repository Guidelines

## Project Structure & Module Organization

The C23 simulator in `src/` implements direct gravity, Barnes–Hut, and FMM
with Plummer softening and global or per-particle leapfrog timesteps.
`forces.c` owns the tree and force kernels, `integrate.c` advances the
simulation, and `online.c` tracks integration error. `study.c` runs the
scenario study and `benchmark.c` drives the fixed-step distribution sweep
through `bench/run_distributions.sh`. Use inputs from the scenario catalog.

- `report/plot.py` is the single figure-generation entry point. It accepts saved
  data paths, applies the shared paper style, and writes all figures as 600-dpi PNGs
  to `report/figures/` and LaTeX tables to `report/tables/`. See `docs/report.md`
  for generation and compilation commands. Add new figure types to the same script; do not add plotting scripts
  under `bench/` or `results/`. Keep raw experiment data in `results/`.
- `tests/data/` holds regression fixtures. Scenario preparation tools live in
  `gen-scenario/`. Its tracked `inputs/` contains saved states and their
  provenance. Keep locally generated inputs in ignored `inputs/generated/`
  and persistent benchmark artifacts in ignored `results/`.

## Editing Workflow

Inspect `git status --short` and the relevant source before editing. The working
tree may contain ongoing changes; preserve unrelated edits and existing results.
Keep changes in the owning module listed above, retain public/private header
boundaries, and use the scenario catalog for comparisons. Update README examples
when command-line behavior changes.

Add behavioral regression coverage for numerical or interface changes, run
`make test`, and inspect the diff for unintended changes. For benchmark runner
or driver changes, also run the end-to-end smoke benchmark below and inspect its
saved artifacts. Avoid rebuilding binaries while benchmarks use them.

## Build and benchmark

Run `make clean && make && make test` to verify the current tree. Clean before switching compiler, OpenMP or LTO settings. OpenMP and LTO default to enabled.

For a smoke benchmark, run `SAMPLES=3 WARMUPS=1 STEPS=2 bench/run_distributions.sh gen-scenario/inputs/pbbs_cube/n256.txt` and inspect the three solver timings in the printed results directory. Compare solvers with the same saved input, timestep and step count. See `bench/README.md` for optional external comparisons and cluster submission.

## Coding Style & Naming Conventions

Use four-space indentation, function opening braces on a separate line, and
control-flow opening braces on the same line. Use `snake_case` for functions and
variables, `PascalCase` for typedefs, and uppercase header guards. Keep private
helpers `static` and read-only callback parameters `const`.

No formatter or linter is configured. Compile cleanly with the existing
`-std=c23 -Wall -Wextra -Wpedantic` flags. Prefer straightforward loops and small
modules over additional abstractions.

## Generating Additional Test Cases

Use the checked-in states in `gen-scenario/inputs/` directly, or generate
random inputs with `gen-scenario/gen_uniform_scenario.py`. The optional
`gen-scenario/prepare.py` script rebuilds the catalog from completed studies.
Both use Python 3's standard library. Run from the repository root.

```sh
python3 gen-scenario/gen_uniform_scenario.py --n 1000 --L 10 \
  --w-min 1 --w-max 100 --v-max 3 --a-max 2 \
  --seed 42

make build/distribution_bench
bench/run_distributions.sh gen-scenario/inputs/generated/instance-n1000-seed42.txt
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
