# Journal figures and tables

The editable manuscript is `report/evaluation.tex`. It reads PNGs from `report/figures/` and LaTeX tables from `report/tables/`.

Run the generator from the repository root with Python and Matplotlib. Supply the evaluation directory containing the comparison, force, and distribution subdirectories.

```sh
python3 report/plot.py --evaluation "$evaluation_root"
python3 report/plot.py --evaluation "$evaluation_root" --only distribution-sweep
```

The first command writes the comparison scaling and force calibration figures and three tables. The second writes one accuracy sweep per measured distribution and body count, using the saved timing samples. Use `--only winners` for the eight-core comparison table or `--only scaling` for the scaling figure and table.

## Build the evaluation PDF

To refresh the manuscript exhibits, set `evaluation_root` to the fixed-step run and `run_root` to the timestep run. From the repository root, run

```sh
python3 report/plot.py --evaluation "$evaluation_root"
python3 report/plot.py --evaluation "$run_root" --only timesteps
```

To compile the manuscript using the saved exhibits, run

```sh
build_dir=$(mktemp -d)
(cd report && latexmk -pdf -halt-on-error -outdir="$build_dir" evaluation.tex) &&
  cp "$build_dir/evaluation.pdf" report/evaluation.pdf
```

## Figures

Design at the final printed width of 7 inches. Export a white-background PNG at 600 dpi (4,200 pixels wide), with height set by the panel layout. Use 9-point serif axis labels and panel titles, 8-point tick and legend labels, and 0.6-point axis rules. Letter panels in reading order. Show units on the axes and keep descriptive prose in the manuscript caption.

Use a charcoal circle for Direct, a blue triangle for Barnes–Hut, and a vermilion square for FMM. For sweeps over opening angle, keep the Barnes–Hut triangle and map θ to viridis over 0.1–0.8. Use outlines for selected means and dashed or dotted lines for references so the marks remain distinguishable in grayscale.

Write each figure caption directly in `report/evaluation.tex`. Newly generated PNGs also carry the plotter's caption in their Description metadata.

```latex
\begin{figure*}
  \centering
  \includegraphics[width=\linewidth]{figures/evaluation-force.png}
  \caption{Force evaluation time and relative force error on Cube and Plummer inputs.}
\end{figure*}
```

## Tables

Load `booktabs` in the manuscript preamble and insert the complete float with, for example, `\input{tables/evaluation-comparison.tex}`. Use a short caption above, units in the column headings, left-aligned distribution names, right-aligned numbers, and horizontal rules around the header and body. In the one-column evaluation, the comparison, distribution, and scaling tables span 6 inches, 4.5 inches, and the full text width, respectively. Match each caption to its table width and label each distribution group once. Define metrics, bold values, and selection symbols in the caption. Apply bold using unrounded values before formatting the cells.

## Dynamic timestep exhibits

Use the fingerprinted directory printed by the timestep launcher as `run_root`. Select one exhibit at a time:

```sh
python3 report/plot.py --evaluation "$run_root" --only timesteps
python3 report/plot.py --evaluation "$run_root" --only timestep-table
```

Each timestep figure adds a row for each PBBS, galaxy merger, or spiral merger input at 4,096 bodies with saved timing samples in the selected run. The RMS figure shows particle-wise position differences as a percentage of the initial half-mass radius. When the samples include `position_ks_max`, a separate figure shows the largest of the three coordinate-wise empirical CDF distances as a fraction. Both figures show Direct, BH, and FMM with a common runtime scale. Each marker uses the error and runtime from the same row of `samples.csv`. The legend identifies step settings by shape and policies by color and fill. Repeats can overlap. For the 16,384-step reference benchmark the table reports the fastest measured fixed and dynamic settings for each solver, their time ratio, and their RMS position differences. Older summaries retain their recorded selections. Append `--input pbbs_plummer/n4096` to render just one saved input. The table fragment is `report/tables/evaluation-timestep-table.tex`.
