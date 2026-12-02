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
