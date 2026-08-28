# EAFD Dataset stage

This directory is the complete boundary of the current project stage. It turns
laboratory images and measurement tables into traceable source manifests and
field-like synthetic images. It does **not** train or evaluate a model.

## What v3 synthesizes

The v3 engine combines two independently seeded axes:

- a parametric morphology asset axis for paste discontinuity, delamination,
  granulation, cracks, and irregular surface loss;
- an observation axis for perspective, crop, light, environment, camera, and
  compression.

Each morphology asset is reused for three different observation scenarios by
default. Changing worker count cannot change either axis, and changing an
observation parameter cannot resample a damage asset. The default 36 variants
cover all five damage factors, their approved partial combinations, explicit
hard negatives, damage-plus-hard-negative examples, and observation-only
examples.

Observation randomization includes:

- perspective, rotation, crop, and phone distance;
- automatic concrete-surface ROI patches that usually remove the laboratory
  specimen boundary and white background;
- spatially non-uniform light, shadow, exposure, gamma, white balance, and
  vignetting;
- wetness, contamination/dust, rough finish, and partial foreground occlusion;
- defocus, motion blur, resolution loss, sensor noise, chromatic shift,
  sharpening, and JPEG compression.

Every output has lossless packed semantic-bit masks and directly trainable binary
PNG projections: a visible total-damage mask, five visible factor masks, a damage
supervision-valid mask, a hard-negative total, and three hard-negative factor
masks. Valid-surface and occlusion masks are also retained. The manifest records
type, generator-control intensity, realized image-space area, visibility, recipe,
parameter values, seed chain, transform trace, constraint decisions, and hashes.
All masks use nearest-neighbour geometry synchronized with the RGB transform. The
binary training masks exclude pixels outside the valid surface and behind
occluders; packed masks preserve full injected support for provenance and QC.

The five generators are engineering priors, not field-validated physics. Their
intensity is a normalized generator control, not damage depth, millimetres, or a
verified field severity grade. Single-factor recipes isolate evidence, while
reviewed engineering-prior combinations preserve independent factor planes and
their real overlap. The total mask is always the exact OR of those five planes.

Early-freeze evidence uses a connected-microcrack gate rather than treating all
five factors as equivalent image-level proof. A `definite` recipe must include
`crack`; a recipe without `crack` is `possible`. After the complete image
geometry, valid-surface clipping, and occlusion, the visible
`damage_microcrack.png` must retain at least one 8-connected, maskable component.
At the 1024-pixel reference scale that component needs at least 24 pixels (never
fewer than 8 after scale adjustment) and a bounding-box diagonal spanning at
least 2.5% of the image diagonal. A definite-intent sample that no longer meets
the gate is retained for `review`, never silently relabeled as a clean positive.

The original freeze-exposed surface is not automatically annotated as clean.
Consequently, `injected_damage_semantic_bits.png` is exact ground truth only for
pixels injected by this generator, and `damage_supervision_valid.png` prevents
unknown source pixels from becoming false negatives. A non-freezing control is
an explicit class-0 source reference in the default protocol; freeze exposure
alone is not promoted to confirmed image damage. Visible injected damage without
a qualifying connected microcrack is possible evidence, not an automatic
positive target. The evidence and target mapping is:

- `definite`: at least one qualifying connected microcrack component;
  `damage_classification_target: 1`;
- `possible`: one or more visible non-crack factor masks but no qualifying
  connected microcrack; target `null`;
- `none`: no visible factor mask on a verified class-0 source; target `0`;
- `unknown`: no visible factor mask and no verified negative source claim;
  target `null`.

There is one intentional precedence rule: if a `definite`-intent recipe loses
its qualifying crack after transformation or occlusion, its result is
`unknown`/`review` even when a companion non-crack factor remains visible. It is
never silently downgraded to an ordinary `possible` sample.

This target is separate from `exposure_target`, which remains
controlled-condition provenance. The gate is an operational maskability rule
for this dataset, not a claim that a surface image alone proves physical cause.

Every eligible `X` source receives the same label-independent scenario banks.
Camera, damage, and hard-negative sampling never read temperature or the
exposure target.
Source-specific spatial fields use deterministic child seeds so textures are not
pixel-identical while distributions remain balanced across exposure classes.

## Expected input layout

```text
raw-root/
├── brightness.csv                       # or the supplied .xlsx workbook
├── A-20-0/
│   ├── 1X.jpg
│   ├── 1Y.jpg
│   ├── 1Y-L.jpg
│   └── ...
├── A-(-5)-0/
└── ...
```

The default filename contract is strict: `<No.><X|Y|Y-L>.<extension>`.
Upload-collision names such as `1X(1).jpg` are quarantined rather than guessed.
`X` is the sole exposed-surface synthesis source. `Y` and `Y-L` are indexed as
auxiliary measurement views and excluded from synthesis. A specimen with no
unique `X` image is reported as missing or duplicate primary surface and is not
silently substituted with another view.

If one directory contains multiple files for the same logical key (for example
both `1X.jpg` and `1X.png`), all are quarantined. The same rule applies when
duplicate `X` candidates are hidden under different nested directories.

The primary join key is `(normalized relative directory, No.)`. Unicode
normalization and a unique `(series, temperature, elapsed, No.)` fallback are
supported, but fuzzy filename matching is not.

### Supplied workbook handling

The wide `명도` sheet is parsed dynamically by locating every `폴더 명` block;
fixed row offsets are not assumed. The parser preserves:

- the raw folder name and the elapsed value written in the sheet;
- X and all six Y measurements;
- the stored average and its formula, when present;
- independently recomputed Y-only and X+Y means;
- workbook, sheet, block, and row provenance.

The known duplicate `A-(-10)-14` header whose second block contains elapsed day
16 is flagged. To make the correction explicit, enable this local override:

```yaml
metadata:
  overrides:
    "명도!W321": "A-(-10)-16"
```

The original cell value remains in provenance. No statistical outlier is
deleted automatically.

The workbook omits a mass unit in its supplementary sheet. The default config
records the project-provided unit `kg` with `mass_unit_source: config`; change or
unset it if the acquisition documentation says otherwise.

## Install and run

```bash
cd Dataset
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# The baseline configuration and JSON schemas are bundled with the package.
# A file passed with -c is merged as an explicit overlay.

# Read-only audit
eafd-dataset -c configs/default.yaml inspect /path/to/raw \
  --metadata /path/to/brightness.xlsx

# Normalize and link sources
eafd-dataset -c configs/default.yaml index /path/to/raw \
  --metadata /path/to/brightness.xlsx \
  -o data/runs/run-001

# Generate from every eligible source
eafd-dataset -c configs/full_synthesis.yaml generate \
  --manifest data/runs/run-001/manifests/source.jsonl \
  --source-root /path/to/raw \
  --workers 16 \
  -o data/runs/run-001

# Static visual QA and manifest/hash validation
eafd-dataset preview data/runs/run-001 -o data/runs/run-001/qc/preview.png
eafd-dataset validate data/runs/run-001
```

Use `--variants 3` for a smoke test before a large run. Existing outputs are not
overwritten unless `--overwrite` is explicit. `--resume` validates source-level
checkpoint shards and reuses completed sources without regeneration. A changed
image or mask, source/config fingerprint mismatch, or altered deterministic byte
is rejected. Each shard has an atomic SHA-256 commit sidecar, and resumed records
are rechecked against source annotations, scenario IDs, schemas, and expected
paths. `--resume` and `--overwrite` cannot be used together.

### CPU parallel execution

The production default targets the provided 16-core/32-thread, 96 GB machine:

- 16 source-major worker processes;
- one BLAS/OpenMP thread per worker;
- at most 32 source tasks in flight;
- one source decode and hash check per worker task, followed by all variants;
- parent-only, source-sorted canonical manifest publication.

The RTX 3090 is not used by this PIL/NumPy/JPEG generation stage. Moving these
small, branch-heavy transforms to CUDA would add transfer and implementation
complexity without a demonstrated gain. The GPU remains available for later
training. `workers=1` and `workers=16` produce byte-identical images, masks, and
synthetic manifests; execution settings are hashed separately from the generation
recipe.

### v2 migration

The required image target and binary-mask artifacts make v3 a breaking output
contract. Re-run `index` and `generate` to create source-manifest v2 and
synthetic/run-manifest v3 records. Archived v2 generation runs are not silently
reinterpreted by the v3 validator; validate them with package 0.2.x or regenerate
them under v3.

## Full synthesis and cross-fit

`full_synthesis` uses every eligible real source. Those same originals cannot
then be described as an untouched independent test set. The source manifest
therefore assigns all time points and indexed views of
`(series, temperature, specimen No.)` to one `split_group_id` and one fold.

For fold `k`, generate a leakage-safe training corpus with:

```bash
eafd-dataset -c configs/crossfit.yaml generate \
  --manifest data/runs/run-001/manifests/source.jsonl \
  --source-root /path/to/raw \
  --exclude-fold k \
  --workers 16 \
  -o data/runs/fold-k
```

## Output contract

```text
data/runs/<run>/
├── run.json
├── config.resolved.yaml
├── manifests/
│   ├── metadata_normalized.csv
│   ├── source.jsonl
│   ├── source.csv
│   ├── generation_sources.jsonl
│   ├── generation_sources.csv
│   ├── synthetic.jsonl
│   └── synthetic.csv
├── images/<source_uid>/<opaque_synthetic_uid>.jpg
├── masks/<source_uid>/<opaque_synthetic_uid>/
│   ├── injected_damage_semantic_bits.png
│   ├── hard_negative_semantic_bits.png
│   ├── damage_total.png
│   ├── damage_paste_film_break.png
│   ├── damage_layer_spalling.png
│   ├── damage_granulation.png
│   ├── damage_microcrack.png
│   ├── damage_irregular_surface_loss.png
│   ├── damage_supervision_valid.png
│   ├── hard_negative_total.png
│   ├── hard_negative_wetness.png
│   ├── hard_negative_contamination.png
│   ├── hard_negative_rough_finish.png
│   ├── valid_surface.png
│   ├── occlusion.png
│   ├── damage_render_change.png
│   ├── procedural_hard_negative_render_change.png
│   └── procedural_hard_negative_support.png
├── .generation/
│   ├── plan.json
│   ├── shards/<source-ordinal>-<source_uid>.jsonl
│   └── shards/<source-ordinal>-<source_uid>.jsonl.sha256
├── mapping/
│   ├── ambiguous.csv
│   ├── unmatched.csv
│   ├── invalid.csv
│   ├── missing_primary_surface.csv
│   ├── duplicate_primary_surface.csv
│   └── metadata_issues.json
└── qc/
    ├── generation_summary.json
    └── validation_summary.json
```

JSONL is canonical; CSV is a review copy. Brightness and temperature are retained
as provenance/experimental metadata and never control randomization intensity.
`exposure_target` is only the controlled exposure-condition target, not an
independently confirmed image-damage label. Training code should use
`damage_classification_target` and exclude its `null` records. In particular,
non-crack factors alone remain `possible` evidence and do not become positive
classification labels.

Damage bits are fixed in this order: paste film break/discontinuity, layer
spalling/delamination, granulation, microcrack, and irregular surface loss.
Hard-negative bits are wetness, contamination, and rough finish. Bit packing and
the five binary planes preserve overlaps that a single class-index mask would
lose. `validate` checks every binary plane against its packed bit, verifies each
total as an exact OR, and recomputes the image target and usable flags. Every
mask path, SHA-256, dimensions, bit mapping, and per-type pixel count is repeated
in the synthetic manifest.
The three render-change/support masks are compact, lossless staged-QC evidence;
they let validation recompute effect recall and leakage without storing three
full reference images per sample.
`hard_negative_scenario_id` composes the procedural hard-negative and observation
scenario IDs; `procedural_hard_negative_scenario_id` and
`observation_confounder_types` retain the two origins explicitly.

QC separates `base geometry → hard negative substrate → damage composite →
observation/camera → decoded output`. This prevents a newly injected crack edge
from being misclassified as image degradation. It checks surface containment,
requested-versus-realized area, damage visibility after occlusion, pair overlap,
render-effect recall/leakage, clipping, dynamic range, edge preservation, hashes,
fold isolation, and exposure-class scenario balance. A failed sample is retained
as `review`; it is never silently converted into a clean sample.

Runtime validation executes the bundled JSON Schema contracts and then performs
cross-record checks that schemas alone cannot express, including source-to-
synthetic annotation equality, training-eligibility derivation, actual image
decode and dimensions, and canonical semantic-bit positions.

Synthetic records are streamed to individually atomic JSONL/CSV outputs instead
of being held as one in-memory list. Workers publish only atomic images, masks,
and completed source shards; the parent publishes canonical manifests only after
ordered reduction. Validation streams record bodies, retains uniqueness indexes,
and caps detailed issue examples at 1,000 while keeping complete issue counts.

What this stage validates is engineering reproducibility and mask/render
consistency. It does not establish that a procedural asset is physically or
field-distribution equivalent to real early freeze damage; that requires later
expert review and downstream real-data evaluation.

## Test

From a source checkout, tests can run without installing the package:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

After `python -m pip install -e .`, the `PYTHONPATH=src` prefix is optional.
