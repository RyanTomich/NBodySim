# Journal figures and tables

Run the generator from the repository root with Python and Matplotlib. Supply the evaluation directory containing the comparison, force, and distribution subdirectories.

```sh
python3 figures/plot.py --evaluation "$evaluation_root"
python3 figures/plot.py --evaluation "$evaluation_root" --only distribution-sweep
```

The first command writes the comparison scaling and force calibration figures and three tables. The second writes one accuracy sweep per measured distribution and body count, using the saved timing samples. Use `--only winners` for the eight-core comparison table or `--only scaling` for the scaling figure and table.

## Figures

Design at the final printed width of 7 inches. Export a white-background PNG at 600 dpi (4,200 pixels wide), with height set by the panel layout. Use 9-point serif axis labels and panel titles, 8-point tick and legend labels, and 0.6-point axis rules. Letter panels in reading order. Show units on the axes and keep descriptive prose in the manuscript caption.

Use a charcoal circle for Direct, a blue triangle for Barnes–Hut, and a vermilion square for FMM. For sweeps over opening angle, keep the Barnes–Hut triangle and map θ to viridis over 0.1–0.8. Use outlines for selected means and dashed or dotted lines for references so the marks remain distinguishable in grayscale.

Each PNG in this directory has a matching caption in `report/<figure-stem>-caption.tex`. The fragment contains the caption text. For a full-width figure in a two-column manuscript, use `graphicx` and insert both files together.

```latex
\begin{figure*}
  \centering
  \includegraphics[width=\linewidth]{figures/evaluation-force.png}
  \caption[Force calibration]{\input{figures/report/evaluation-force-caption.tex}}
\end{figure*}
```

## Tables

Load `booktabs` in the manuscript preamble and insert the complete float with, for example, `\input{figures/report/evaluation-comparison.tex}`. Use a short caption above, units in the column headings, left-aligned distribution names, right-aligned numbers, and horizontal rules around the header and body. Separate distribution groups with white space. Explain bold values, missing data, and selection symbols below the table. Apply bold using unrounded values before formatting the cells.

## Dynamic timestep exhibits

Use the fingerprinted directory printed by the timestep launcher as `run_root`. Select one exhibit at a time:

```sh
python3 figures/plot.py --evaluation "$run_root" --only timesteps
python3 figures/plot.py --evaluation "$run_root" --only timestep-table
python3 figures/plot.py --evaluation "$run_root" --only timestep-scaling
```

The pilot figure adds a row for each completed Plummer or cube input at 4,096 bodies. The panels compare Direct, Barnes–Hut, and FMM. Read the lowest fixed and dynamic points left of the accuracy ceiling. The table reports their time ratio and achieved errors. The scaling figures compare each policy with its own one-core run and mark errors above the ceiling. Append `--input pbbs_plummer/n4096` to render just one saved input. Figures and their LaTeX captions use the regular 600-dpi export. The table fragment is `report/evaluation-timestep-table.tex`.
