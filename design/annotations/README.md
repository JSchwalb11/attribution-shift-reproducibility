# Original study-created visible-object geometry

`study-created-visible-regions.json` contains the 30 final reference regions
that originate in the study's own RGB visual review, rather than ImageNet XML
or PartImageNet segmentation-derived geometry. Image identifiers match
`../photo-roster.csv`. Coordinates describe half-open rectangles on a common
224 by 224 resized-image grid; multiple rectangles form their union.

The records consist of 28 study visual proposals endorsed by the author as a
group, one region for the author-identified helicopter, and one proposed
envelope of overlapping fish whose presence the author confirmed. The fish
envelope is not an independently validated individual-instance geometry. The
other reviewed boxes likewise lack independent per-box adjudication.

This intentionally limited selection omits all published annotation-derived
geometry, alternate-class reference records, source image pixels, segmentation
masks, model assignments or outputs, and outcome measurements. It is a
descriptive original study annotation subset, not the complete localization
reference catalog or an acquisition workflow.

The creators authorize this original descriptive data under CC BY 4.0 as
stated in `../../LICENSE-DATA.md`. Cite `../../CITATION.cff` and the archived
release version. This license does not extend to upstream photographs or
published annotations. Source dataset provenance is identified in
`../source-provenance.csv`.
