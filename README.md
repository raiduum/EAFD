# EAFD

EAFD is organized as a staged research project. The current implementation is
[`RawSynthesis/`](RawSynthesis/), a manifest-driven synthetic-data pipeline for
the four current early-age frost-damage factors `C/F/G/D` and their exact
`EAFD` union.

Training and evaluation code should consume its versioned manifests instead of
importing internal modules.
