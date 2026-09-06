# EAFD

EAFD is organized as a staged research project:

- [`RawSynthesis/`](RawSynthesis/): manifest-driven synthetic data for the four
  early-age frost-damage factors `C/F/G/D` and their exact `EAFD` union.
- [`Training/`](Training/): single-file ConvNeXt V2-Base segmentation training,
  validated dataset indexing, bounded caching, checkpoint resume, evaluation,
  and native-resolution tiled inference. See its README for installation and
  server commands. This first training implementation does not estimate H/M/L
  scores or calibrated physical frost-damage probabilities.

Training and evaluation code should consume its versioned manifests instead of
importing internal modules.
