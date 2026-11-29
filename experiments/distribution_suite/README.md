# Initial distributions

The catalog covers 88 saved initial states across 14 families. Run `prepare.py`
to copy the states and their provenance from completed studies into `inputs/`.

## Scenario catalog

| Family (`inputs/` subfolder) | Body counts | States | Origin |
| --- | --- | ---: | --- |
| `pbbs_cube`, `pbbs_shell`, `pbbs_plummer`, `pbbs_ball`, `pbbs_kuzmin` | 256, 1024, 4096, 10000 | 20 | Native PBBS distributions with equal masses and total mass 1. |
| `synthetic_uniform`, `synthetic_clusters`, `synthetic_core_halo`, `synthetic_disk`, `synthetic_filament`, `synthetic_close_pairs`, `synthetic_unequal_masses` | 256, 2048, 10000 | 63 | Seeds 42, 43, and 44 at each size. Each cold start has zero velocity, total mass 1, and initial RMS radius 1. |
| `galaxy_merger` | 256, 1024, 4096, 10000 | 4 | Original GalaxyMerger-derived, pre-relaxed two-disk setup. |
| `spiral_merger` | 4096 | 1 | Revised live bulge, disk, and halo model with seeded spiral arms. The original movie used Plummer-softened gravity with `G=1` and `epsilon=0.06`. |

Each input starts with the body count, followed by one row per body in the
order `mass x y z vx vy vz ax ay az`. Each state has a sibling `.source.json`
file. For example, the synthetic disk at 2048 bodies with seed 42 produces
`inputs/synthetic_disk/n2048_seed42.txt` and `n2048_seed42.source.json`.
Families without a seed in the filename use names such as `pbbs_cube/n256.txt`.

## Preparation

From the repository root, collect the inputs from the saved studies with

```sh
python3 experiments/distribution_suite/prepare.py
```

By default, the script reads the repository-distribution study, two synthetic
studies, and the revised spiral-merger movie study. Use `--repository-study`,
`--synthetic-studies`, and `--spiral-study` for alternate source directories,
or `--output` to choose the destination.

Before copying, the script checks body counts, finite state values, positive
masses, and unique positions. It preserves the source bytes and refuses to
overwrite a locally modified input. Git ignores the prepared `inputs/`
directory. Copy that directory as a unit to keep each state with its provenance.
