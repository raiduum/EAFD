# EAFD Raw Synthesis

`eafd-raw-synth` creates deterministic synthetic RGB images and four-factor
Early-Age Frost Damage (EAFD) masks. Version 0.10.0 uses one coherent,
whole-specimen `surface_atlas` per eligible annotated donor source. The
supported factors are only:

- `C`: connected microcracking
- `F`: loss of surface-film continuity
- `G`: granulation or powdering
- `D`: delamination or irregular surface loss
- `EAFD`: the exact union `C | F | G | D`

Legacy fifth-factor names, annotation-confidence suffixes, and the old local
surface-patch geometry are not part of the v0.10 contract.

## Input contract

An annotated donor directory such as `Frozen` is a flat directory containing
source RGB files, binary factor masks, and the authoritative annotation
manifest. A source image is named, for example, `-20_17_14.jpg`; its masks use
the same stem and the factor and retained level, for example
`-20_17_14_F_M.png`.

Masks use black foreground on a white background. Only `C`, `F`, `G`, `D`, and
`EAFD` are accepted. For every source:

- the specimen ROI is the denominator for F/G/D area scoring, never the full
  rectangular image;
- `D` must be a subset of `F` (`D ⊆ F`);
- `EAFD` must equal the exact retained union `C | F | G | D`;
- `H` means score `>= 0.75`;
- `M` means `0.50 <= score < 0.75`;
- `L` means `0.25 <= score < 0.50`;
- a factor with score `< 0.25` is omitted and has no mask file;
- if the aggregate EAFD score is `< 0.25`, the EAFD mask is also omitted.

Donor preparation validates the manifest, masks, specimen ROI, mask polarity,
scores, levels, `D ⊆ F`, and the exact EAFD union. It fails closed rather than
silently repairing an inconsistent annotation set.

`Normal` is a separate source-only background directory. It must contain clean
RGB images and is prepared with `prepare-backgrounds`; it is never treated as
an annotated donor set.

## Four-factor scoring

F/G/D scores are piecewise-linear functions of retained factor area divided by
specimen ROI area. C remains detector- and geometry-derived. Scores below 0.25
are zeroed before aggregation. The aggregate model is:

```text
logit(P) = -1.28
           + 2.92 C
           + 1.85 F
           + 0.80 G
           + 1.44 D
           + 0.80 (C * F)
           + 0.80 (C * G)

P = sigmoid(logit(P))
```

The final EAFD level is assigned from `P` with the same H/M/L thresholds. If it
is retained, its written pixels are still the exact union of the retained
factor masks; the aggregate score changes the level, not the union geometry.
When D is retained and F would otherwise be absent, F is promoted to L so the
physical `D ⊆ F` postcondition remains true.

## Version 0.10 donor representation

`prepare-donors` creates an `eafd.factor_asset_bank.v10` bank.

For each eligible surface-bearing Frozen source, preparation writes one
whole-specimen `surface_atlas` NPZ in source specimen-bounding-box coordinates.
That single physical payload contains four fixed canonical semantic planes in
the order C/F/G/D; a factor absent from the source is represented by a zero
plane. The F, G, and D primary-factor records are sampling aliases that point
to the same NPZ and SHA-256 digest. They do not create independently cropped or
warped copies. Consequently, the source's spatial relationships among F/G/D
and any co-located C are preserved through one transform.

Local factor patches remain only for C and are used only by `C_ONLY`. F/G/D are
always transferred together through a single coherent atlas transform.

The default injected-profile probabilities are:

```text
C_ONLY          0.05
C_WITH_SURFACE  0.35
SURFACE_ONLY    0.60
```

Their exact placement contracts are:

- `C_ONLY`: one or two local C patches;
- `C_WITH_SURFACE`: exactly one atlas containing retained C and at least one
  surface factor;
- `SURFACE_ONLY`: exactly one atlas with surface damage and no retained C.

For either surface profile, the primary surface factor is sampled with default
F/G/D probabilities `0.25 / 0.40 / 0.35`. An atlas is placed as close as the
integer pixel lattice permits to the recipient specimen bounding-box center.
The realized center, rather than the unquantized request, must be within 0.75
pixel of that target. Its square ROI is the smallest
eligible bucket at least 1.20 times the recipient specimen bounding-box
diameter. Deterministic 64-pixel buckets above the output size are valid
because the rotated canvas is clipped only when pasted. The transformed donor
specimen domain must cover every recipient specimen pixel; otherwise the
attempt is rejected. This keeps a donor circle or rounded-square edge outside
the recipient instead of stamping it into the training mask.

For rectangular outputs, the overscan bucket ceiling is derived from the
longer output side. A recipient whose resolved ROI/specimen ratio cannot meet
the configured geometry bounds is rejected before composition rather than
repeating an impossible candidate through the inject retry budget.

Rotation uses a same-parity, diagonal-padded square canvas. Padding prevents
corner clipping at non-zero angles, while matching the nominal canvas parity
keeps pixel centers coincident and preserves the exact zero-degree coordinate
mapping. RGB appearance, alpha, and all four semantic planes receive the same
resize, placement, and rotation. After semantic resampling, `D ⊆ F` is
re-applied as a hard postcondition.

The generator verifies one surface-atlas placement for every surface profile,
the actual parity-aware paste center, the smallest covering ROI bucket, and
the allowed ROI-to-recipient-diameter range before publication. Provenance
records both the requested and realized center. These are synthesis integrity
checks; they are not additional EAFD factors or score inputs.

## Appearance model

Donor appearance is encoded relative to a specimen-only, normalized
low-frequency illumination field and harmonized to the recipient. It does not
expand sparse unannotated pixels, which avoids radial Voronoi seams when a
surface annotation covers nearly the entire donor. RGB changes outside the
final retained exact EAFD union are restored from the clean background before
observation augmentation and sealed again afterward.

Every prepared atlas and C patch hard-zeros luminance, chroma, and alpha
outside its canonical semantic union. The loader attests that invariant, and
the same hard zero is re-applied after rotation. Interpolation therefore cannot
turn an unannotated donor neighborhood into a faint synthetic appearance
signal.

When retained EAFD reaches the sealed recipient specimen boundary, only its
RGB residual receives an inner cosine feather. The default width is 1.5625% of
the shorter output dimension (16 pixels for 1024 x 1024). Factor masks and the
exact EAFD union are not eroded or redefined. After observation and feathering,
the final lossless 8-bit RGB is compared with the identically observed clean
background using CIE Lab Delta E 76. At least 80% of the injected EAFD union
and 80% of every injected retained factor must have Delta E >= 2.0; otherwise
the inject attempt is rejected and deterministically retried. This prevents a
small rim-only factor from retaining a positive label after its appearance has
become visually negligible.

Local `C_ONLY` crack patches use a small, attested visibility floor after
resampling (`alpha >= 0.20`, effective log-luminance ratio `<= -0.10`) so a
retained thin crack cannot become a label-only interpolation trace. This floor
applies only to local C geometry; it does not alter F/G/D surface atlases.

The optional local-luminance auxiliary is a bounded, stochastic supporting
signal. Depending on retained H/M/L severity, it may apply a small additional
darkening inside retained EAFD pixels. It is deliberately absent from many
samples and never changes masks or scores, so brightness cannot become an
independent label shortcut.

## Install

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[gpu]'
```

The default production device is CUDA. For a local Apple-silicon check, put the
global override before the subcommand, for example
`eafd-raw-synth --device mps generate ...`. CPU is supported with
`--device cpu`, but is considerably slower.

## Prepare Frozen donors for v0.10

A fresh donor preparation is mandatory. A v0.9 or earlier bank cannot be
reused because the schema and physical payload changed to the whole-specimen
atlas architecture. Development v10 banks made before the current
`semantic_union_hard_zero_v1` appearance policy are also rejected and must be
prepared again.

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Frozen \
  --annotation-manifest /data/Raw_data/Frozen/EAFD_all_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v100/Frozen
```

This does not modify `Frozen`. It writes the validated raw manifest and the v10
asset bank under:

```text
/data/Raw_data/eafd_work_v100/Frozen/
├── raw_manifest.json
└── asset_bank/
    ├── asset_manifest.json
    └── assets/
```

If the source dataset was prepared on another machine, the annotation manifest
may reference a sealed producer-side ROI artifact bundle. Move the manifest,
its relative artifact directory, and the RGB/mask tree together. A mismatched
or missing sealed ROI is rejected instead of being recomputed differently.

## Prepare or reuse Normal backgrounds

An existing `eafd.background_manifest.v1` Normal bundle remains reusable in
v0.10. No new Normal preparation is required when its source RGB tree and
sealed ROI artifacts still occupy the same relative layout. For example, an
existing path may remain:

```text
/data/Raw_data/eafd_work_v080/Normal/background_manifest.json
```

If no valid background manifest exists, create one:

```bash
eafd-raw-synth prepare-backgrounds \
  --raw-dir /data/Raw_data/Normal \
  --work-dir /data/Raw_data/eafd_work_v100/Normal
```

This command also leaves the Normal source directory unchanged.

## Generate a 1,000-image validation set

With the default configuration, synthesis uses `inject: 0.95` and
`no_injection: 0.05`. Thus approximately 5% of the deterministic schedule is
kept as clean negative data; setting injection to 1.0 is not required and is
not recommended for the initial training distribution.

```bash
eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v080/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v100/Frozen/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_frozen_v100_1000 \
  --start-index 0 \
  --count 1000
```

Use a new or empty output directory. The default round-robin background
schedule has capacity:

```text
number_of_Normal_backgrounds * synthesis.samples_per_background
```

The default `samples_per_background` is 10. If the available Normal count makes
capacity smaller than 1,000, raise it in a version-4 YAML override and pass the
same file with `--config` before `generate`.

The public default YAML exposes only controls that affect the v0.10 atlas or
local-C pipeline. Legacy local F/G/D patch-selection, multi-slot scale,
periphery/coupling, composite-patch, and tight-crop fields are intentionally
omitted. The resolver retains their historical constants internally only so
existing v0.10 bank, recipe, and RNG fingerprints remain stable; attempting to
override one is a configuration error. Remove such fields when migrating a
copied v0.9-era configuration.

## Scale to 100,000 images

First review the 1,000-image validation set and its `run_summary.json`. For the
initial trusted 100,000-image training set, use Frozen donors only. Set:

```text
samples_per_background >= ceil(100000 / number_of_Normal_backgrounds)
```

For example, with exactly 115 Normal backgrounds, create
`/data/Raw_data/configs/v100_100k.yaml`:

```yaml
version: 4
synthesis:
  samples_per_background: 870
```

Then run:

```bash
eafd-raw-synth \
  --config /data/Raw_data/configs/v100_100k.yaml \
  generate \
  --background-manifest /data/Raw_data/eafd_work_v080/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v100/Frozen/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_frozen_v100_100000 \
  --start-index 0 \
  --count 100000
```

The same immutable config, background manifest, bank, and seed must be used for
all chunks if generation is split. Use disjoint `--start-index` ranges, ensure
`start_index + count` never exceeds capacity, and give each chunk a separate
empty output directory.

## Optional Ambiguous donors

`Ambiguous` may be prepared into its own v10 bank and supplied by repeating
`--asset-bank`:

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Ambiguous \
  --annotation-manifest /data/Raw_data/Ambiguous/EAFD_all_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v100/Ambiguous
```

```bash
eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v080/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v100/Frozen/asset_bank \
  --asset-bank /data/Raw_data/eafd_work_v100/Ambiguous/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_mixed_v100_1000 \
  --start-index 0 \
  --count 1000
```

Ambiguous is not a definitively confirmed EAFD donor population. Keep it as an
optional ablation or later robustness source; do not mix it into the initial
trusted Frozen-only 100,000-image set.

## Determinism and output

The schedule is deterministic for a fixed config, seed, manifests, donor-bank
fingerprints, start index, and count. Backgrounds are traversed round-robin, so
no small fixed block monopolizes the run. Donor-bank order is canonicalized;
duplicate banks and self-donor use are rejected.

Each published sample contains:

- one synthetic PNG image;
- zero or one retained mask per C/F/G/D factor;
- zero or one exact-union EAFD mask;
- a JSON provenance record with recipe, source, placement, scores, levels,
  integrity measurements, and hashes.

Synthetic RGB output is lossless PNG only. This is required so the post-seal
guarantee remains exact after writing; lossy JPEG compression could alter
pixels outside the retained EAFD mask. Per-sample provenance exposes the final
gate at `label_consistency.postseal_appearance_support`, and the run summary
reports accepted post-seal EAFD and per-factor Delta E support distributions.

Mask filenames retain only the H/M/L result, for example
`<id>_G_M.png` or `<id>_EAFD_H.png`. A factor or aggregate below 0.25 has no
mask file and is recorded as `omitted_below_0.25` in provenance.

Current principal schema IDs are:

```text
eafd.raw_manifest.v3
eafd.background_manifest.v1
eafd.factor_asset_bank.v10
eafd.synthetic_record.v10
eafd.synthesis_run_summary.v10
```

`run_summary.json` records requested and realized recipe/profile counts,
background coverage, donor-bank identities, atlas-placement alignment,
appearance support, exact-union sealing, retries, and output hashes. Inspect it
before promoting a generated dataset to training.
