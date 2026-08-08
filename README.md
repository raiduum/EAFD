# EAFD

EAFD is organized as a staged research project. The current implementation is
limited to [`Dataset/`](Dataset/): source-data indexing, metadata linkage,
reproducible domain randomization, lineage manifests, and quality control.

Training and evaluation code should consume the versioned manifests produced by
the Dataset stage instead of importing its internal modules.
