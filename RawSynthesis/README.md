# EAFD Raw Synthesis

`eafd-raw-synth` builds deterministic synthetic RGB data from the current EAFD
four-factor masks. Version 0.3 is a breaking contract update: legacy five-factor
names, annotation-confidence labels, confirmation suffixes, and the
`definite/possible` C gate are not supported.

## Authoritative input contract

Every raw directory must contain an authoritative mask manifest. Use
`EAFD_all_mask_manifest.json` by default or pass another file with
`--annotation-manifest`. The manifest, not filename discovery, is the label
authority. When the default name is absent, one unique
`EAFD_*_mask_manifest.json` file is auto-discovered (including the Ambiguous
dataset manifest). It must contain exactly five logical rows per original:

| Code | Meaning |
|---|---|
| `C` | connected microcracks |
| `F` | paste/film continuity loss |
| `G` | granulation and powdering |
| `D` | delamination and irregular surface loss |
| `EAFD` | exact union of retained `C/F/G/D` masks |

Example retained files:

```text
-5_9_20.jpg
-5_9_20_C_M.png
-5_9_20_F_H.png
-5_9_20_G_M.png
-5_9_20_D_L.png
-5_9_20_EAFD_H.png
EAFD_all_mask_manifest.json
```

Levels are score bands, not annotation confidence:

```text
score >= 0.75             H
0.50 <= score < 0.75     M
0.25 <= score < 0.50     L
score < 0.25              omitted_below_0.25 (no physical mask file)
```

The indexer only materializes a zero mask when the authoritative manifest proves
that the row is `omitted_below_0.25`. A missing retained file is an error.

Indexing verifies raw/mask hashes and dimensions, strict RGB black/white masks,
integer-count-derived score bands, uniform automatic provenance and dependency
attestations, detector-attested C scores, `D` as a subset of `F`, and
pixel-exact `EAFD == C | F | G | D`. Legacy mask files are rejected.
Unmanifested original images and stale current-contract masks are also fatal;
unrelated diagnostic images remain listed as warnings.
The DINO specimen ROI path and SHA sealed in each row's dependency attestation
are still required and verified, but that file is a QA-only model artifact and
is never used as synthesis geometry. The authoritative specimen surface is a
full-resolution production ROI artifact sealed in every row's dependency
attestation with its relative path, file hash, canonical geometry hash, pixel
count, source hash, dimensions, fixed policy ID
(`production_nominal_radial_ellipse_v1`), policy fingerprint, and
producer-runtime fingerprint. It is generated once in the annotation
environment by radial boundary detection, ellipse fitting, and nearest-neighbour
restoration. Consumers never rerun that floating-point geometry because its
rasterization may differ across CPU architectures. The artifact and all of its
attestations are rechecked whenever the sample is consumed. The production ROI
must exactly reproduce the manifest's specimen-area denominator, and every
stored factor/EAFD pixel must be inside it. A mismatch is fatal; the tool never
expands, clips, or otherwise edits authoritative label geometry to make it fit.

## Scoring contract

For `F/G/D`, synthetic scores are recalculated from the final visible mask area
divided by the sealed production nominal ROI area, using the production
knots:

```text
F: 0.18, 0.42, 0.525, 0.65
G: 0.18, 0.425, 0.53, 0.65
D: 0.07, 0.235, 0.34, 0.45
```

Because retained `D` geometry must remain inside `F`, a retained D plane also
promotes its containing F plane to the minimum L score when area scoring alone
would otherwise omit F.

`C` is detector-derived and cannot be reconstructed from area alone. The
synthetic policy preserves the maximum contributing source C score only when a
valid connected C geometry remains visible (`C_source_max_after_geometry_gate_v1`).
C is strong positive evidence but is never a mandatory gate; H/M/L can be
produced from `F/G/D` without C.

Scores below 0.25 are zeroed before aggregation:

```text
logit(P) = -1.28
           + 2.92 C + 1.85 F + 0.80 G + 1.44 D
           + 0.80 (C * F) + 0.80 (C * G)
P = sigmoid(logit(P))
```

The resulting `P` uses the same H/M/L/omission thresholds. Output `EAFD` is
always rebuilt as the exact union of the retained factor masks; it is not a
separate high-confidence subset.

## Installation

```bash
cd RawSynthesis
python -m pip install -e '.[gpu,test]'
```

Use the Torch build appropriate for the target CUDA environment. CPU mode is
available for validation and small smoke tests.

## Commands

For an older four-factor annotation manifest that predates portable ROI seals,
run this exactly once in the original annotation environment and use the output
manifest afterward. The source manifest must contain the original pipeline
runtime and ROI-generator source attestations. The generated geometry must also
match the independently sealed DINO QA ROI pixel-for-pixel; four known legacy
localization exceptions are instead bound to their raw-image hash and expected
canonical geometry hash. The command refuses a runtime/source mismatch, a
same-area-but-different geometry, an existing seal, an existing output manifest,
or an existing artifact directory. This prevents a Linux/x86 rerun from
silently replacing geometry first produced on macOS/ARM (and vice versa):

```bash
eafd-raw-synth seal-rois \
  --raw-dir /data/Frozen \
  --annotation-manifest /data/Frozen/EAFD_all_mask_manifest.json \
  --output-manifest /data/Frozen/EAFD_all_mask_manifest.portable.json
```

This writes small authoritative artifacts below
`.eafd_batch/production_nominal_roi_v1/`. The output manifest is explicit, so
the command never silently overwrites its input. Artifacts are staged in an
exclusive temporary directory and published only after the complete batch
passes. The artifact directory must be a new direct child of `.eafd_batch` and
the output manifest must be a new `.json` file outside `.eafd_batch`. Keep the
hidden `.eafd_batch` directory with the raw folder when moving the dataset to
another machine.

Validate and index:

```bash
eafd-raw-synth --device cpu index \
  --raw-dir /data/Frozen \
  --annotation-manifest /data/Frozen/EAFD_all_mask_manifest.portable.json \
  --manifest /work/raw_manifest.json
```

Index and build the four-plane asset bank:

```bash
eafd-raw-synth prepare \
  --raw-dir /data/Frozen \
  --annotation-manifest /data/Frozen/EAFD_all_mask_manifest.portable.json \
  --work-dir /work/eafd
```

Generate a range:

```bash
eafd-raw-synth generate \
  --manifest /work/eafd/raw_manifest.json \
  --asset-bank /work/eafd/asset_bank \
  --output /output/run_001 \
  --start-index 0 --count 1000
```

Or run preparation and generation together:

```bash
eafd-raw-synth run \
  --raw-dir /data/Frozen \
  --annotation-manifest /data/Frozen/EAFD_all_mask_manifest.portable.json \
  --work-dir /work/eafd \
  --output /output/run_001
```

`inject` recipes select one or more real C/F/G/D assets without imposing a C
companion rule. `no_injection` changes only observation conditions; it does not
force a clean label when the background is already damaged. All final labels
are derived after compositing.

## Output and schema versions

Only retained masks are written:

```text
images/syn_<dataset>_<index>.png
masks/syn_<dataset>_<index>_C_M.png
masks/syn_<dataset>_<index>_F_H.png
masks/syn_<dataset>_<index>_EAFD_H.png
synthetic_manifest.jsonl
run_summary.json
```

Current incompatible schemas are:

```text
eafd.raw_manifest.v3
eafd.factor_asset_bank.v3
eafd.synthetic_record.v2
eafd.synthesis_run_summary.v2
```

Asset banks and raw manifests from earlier versions must be rebuilt. Synthetic records preserve
factor scores and levels, EAFD score and level, source-score snapshots,
specimen pixel count, scoring policy IDs, recipes, and file hashes for replay
and audit. The run summary also stores the full effective configuration, seed,
and its stable fingerprint. Raw manifests also seal the exact index, scoring,
production specimen-ROI, and C-geometry policies. Raw RGB, retained masks,
sealed production ROI artifacts, DINO QA dependency artifacts, and NPZ factor
assets are hash-checked again when they are consumed. Post-index mutation
therefore fails instead of silently changing a run.
