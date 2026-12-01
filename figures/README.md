# Numerical visualization

These are reproducible, vector-format companion views of the numerical evidence,
not copies of the submitted manuscript artwork. Run the root analysis, then:

```sh
python figures/reproduce.py --clean-results /path/to/results/clean --output /path/to/vector-plots
```

The root runner invokes this automatically. A notebook provides an alternative
interactive entry point. It contains no embedded images or executed outputs.

**Clean matched tracking and cost.** Sixteen matched criteria are shown on
22,050 eligible blocks. Values are independently recomputed from the released
clean evidence. The full run shows pointwise crossed-bootstrap 95% intervals;
the fast run shows points alone. Recorded time is the paired metric scoring
cost, not a new wall-clock benchmark. The zero line marks zero rank correlation;
time uses a logarithmic axis.

**Reported repeat summary.** Thirteen explainers; the clean repeat mean and
crossed-bootstrap values in the input table were independently verified by
the supporting analysis, while the second-condition values use the archived
publication-level summary. Symbols identify conditions; bars denote pointwise
95% intervals. The archived second-condition results are not independently
re-estimated by the plotting code.

Both views export SVG and PDF with editable text. Original photographed
examples and individual attribution maps are outside the public release.
