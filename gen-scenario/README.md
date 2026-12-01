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
