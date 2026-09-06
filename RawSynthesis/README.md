# EAFD Raw Synthesis

`eafd-raw-synth` creates deterministic synthetic RGB images and four-factor
Early-Age Frost Damage (EAFD) masks. Version 0.11.5 uses one whole-specimen
`surface_atlas` for every surface recipe. CF/CFG pair that atlas with a local
C patch, while CFGD retains one coherent atlas. Surface-atlas C geometry stays
at the source specimen-bounding-box resolution until generation. Split CF/CFG
also enforce a final retained-mask C-to-surface relationship before publication.
The supported factors are only:

- `C`: connected microcracking
- `F`: loss of surface-film continuity
- `G`: granulation or powdering
- `D`: delamination or irregular surface loss
- `EAFD`: the exact union `C | F | G | D`

Legacy fifth-factor names, annotation-confidence suffixes, and the old local
surface-patch geometry are not part of the v0.11 contract.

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

## Version 0.11 donor representation

`prepare-donors` creates an `eafd.factor_asset_bank.v11` bank.

For each eligible surface-bearing Frozen source, preparation writes one
whole-specimen `surface_atlas` NPZ in source specimen-bounding-box coordinates.
That single physical payload contains four fixed normalized semantic planes in
the order C/F/G/D; a factor absent from the source is represented by a zero
plane. It also contains a separately attested, binary native-resolution C mask
in source specimen-bounding-box coordinates. The normalized C plane bounds the
appearance support but is not the authoritative C label geometry. The F, G,
and D primary-factor records are sampling aliases that point to the same NPZ
and SHA-256 digest. They do not create independently cropped or warped copies.
Consequently, the source's spatial relationships are retained in one common
placement frame without forcing thin C geometry through the 512-pixel atlas
label grid.

Local factor patches remain only for C. They are used by `C_ONLY` and as the
second, topmost placement in split CF/CFG recipes. F/G/D are always transferred
through a single whole-specimen atlas transform.

The default injected-profile probabilities are:

```text
C_ONLY          0.05
C_WITH_SURFACE  0.35
SURFACE_ONLY    0.60
```

Their exact placement contracts are:

- `C_ONLY`: one or two local C patches;
- `C_WITH_SURFACE`: CF and CFG use one exact F or FG atlas followed by one
  local C patch; CFGD uses one coherent C/F/G/D atlas;
- `SURFACE_ONLY`: exactly one atlas with surface damage and no retained C.

The profile probabilities remain `0.05 / 0.35 / 0.60`; v0.11 does not rebalance
H/M/L levels. The score model and H/M/L thresholds determine the retained
level exactly as before, so the default distribution intentionally remains
weighted toward strong, H-level training examples.

An exact pattern remains fixed across composition retries. The default retry
budget is 512 attempts so a sparse pattern-specific donor pool is not rejected
prematurely; this does not relax the Delta-E appearance gates or change an
already accepted earlier candidate. Attempt zero still samples the complete
configured residual-strength interval `[0.75, 1.25]`. Only after a candidate
has failed the unchanged visibility checks do retries sample the existing
upper stratum `[1.15, 1.25]`; the maximum strength stays unchanged.

Within each surface profile, v0.11 first selects an exact semantic pattern.
The conditional defaults are:

```text
C_WITH_SURFACE:  CF 0.20, CFG 0.35, CFGD 0.45
SURFACE_ONLY:    F  0.02, FG  0.08, FGD  0.90
```

For CF/CFG, only an exact F/FG surface atlas and an exact C-only local patch are
eligible. The atlas is composed at z-order 0 and C at z-order 1 so specimen-scale
surface appearance cannot erase the thin crack. The C source is selected before
its component, preventing a crack-rich donor from dominating only because it
contains more annotated pieces. CFGD still requires one exact coherent CFGD
atlas. An absent realizable pattern is removed and the remaining probabilities
are normalized. This expands CF/CFG from the small coherent-donor pools without
changing the requested factor pattern, the strict appearance gates, or the
intentionally H-heavy level policy. After the pattern is fixed, its primary
surface sampling alias is selected with the unchanged F/G/D probabilities
`0.25 / 0.40 / 0.35`.

Version 0.11.5 assigns every split CF/CFG target one deterministic spatial mode,
fixed across all retries:

```text
overlap      0.55
adjacent     0.25
independent  0.20
```

The relationship is measured from the final retained binary C mask against
`F | G | D` after transformation and recipient clipping; placement centers are
not used as a proxy. `overlap` requires at least 10% of C to overlap the surface
union and at least 60% of C to lie within 2% of the specimen equivalent
diameter. Except when surface damage already covers at least 70% of the
specimen, overlap above 85% is rejected to limit a spatial shortcut. `adjacent`
allows at most 35% overlap, requires a minimum gap no larger than 1% of the
equivalent diameter, and requires at least 30% of C in the same 2% near band.
For both coupled modes, every major C component must remain within 3.5% of the
surface union. `independent` deliberately retains the remaining 20% without a
C-to-surface proximity constraint.

The selected mode is fail-closed: a geometrically nonconforming candidate is
rejected and retried without changing its target mode. Per-sample recipe and
label-consistency provenance record the selected mode, retained-mask
measurements, failures, and retry counts. `run_summary.json` reports accepted
mode counts, coupled fraction, rejection reasons, and metric distributions by
mode.

For `adjacent`, early proposals retain uniform spatial sampling. Once retry
recovery starts at attempt 16, the sampler draws the local C center from the
recipient specimen periphery before validating the actual final masks. If that
candidate passes every retention, surface-geometry, and pre/post-seal
appearance gate but fails only the adjacent relation, the resolver holds the
surface atlas, rotation, and strength fixed and translates the exact retained C
mask against the actual retained `F | G | D` support. It prefers the nearest
valid translation with at least 99.5% of C in the recipient visibility core,
when one exists. If the first full recomposition fails, it can try up to eight
deterministic, spatially separated boundary translations; every candidate runs
the complete compositor and all gates again.
This keeps ordinary spatial diversity while rescuing the good-surface/good-C
joint-constraint failures that random retries cannot reliably align. It is only
a proposal optimization: the same overlap, gap, near-band, appearance, and
retention gates still decide acceptance. The production retry budget is 512
recipe attempts (bounded at 1,024 for explicit overrides); same-attempt guided
composition evaluations are separately recorded in provenance. The asset
tensor cache defaults to 64 items and the asynchronous writer to two workers
to avoid retaining several GiB during long runs. An aborted writer now drains
its successful pending prefix into the diagnostic manifest instead of leaving
those completed records orphaned. Each manifest row also records the configured
retry limit and both recipe fingerprints, so a failed run can be diagnosed
from its partial manifest without guessing which defaults were active.

For `overlap`, a final bounded recovery runs only after all ordinary recipe
attempts fail. It retains at most eight recipes that passed every non-relation
gate, replays them, and proposes up to eight C translations per replay against
the actual retained surface. The same overlap minimum/maximum, near-band,
major-component, visibility, and retention checks apply after full recomposition.
Donors, C shape, rotation, strength, observation, and the target remain fixed.
Previously accepted indices never enter this fallback. Provenance records
`exhausted_overlap_recovery`; `accepted_attempt` identifies the source recipe,
while `recipe_attempts_evaluated` counts the complete ordinary search and
`composition_evaluations` also counts replays and guided recompositions.

Before the first composition, `run_context.json` saves resolved configuration,
input fingerprints, the requested index range, and execution/source provenance.
Composition and writer failures preserve `failure.json` with the original
exception, retry diagnostics, current batch, and committed manifest count.
The `.failed` directory preserves the completed prefix; it is not a completed
dataset. A failure inside a batch may leave that entire batch unwritten, so
the last committed manifest index determines where continuation starts.

An atlas is placed as close as the integer pixel lattice permits to the
recipient specimen bounding-box center.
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
mapping. RGB appearance, alpha, and F/G/D receive the common normalized-atlas
transform. Surface-atlas C instead receives the same placement and rotation
parameters directly from its native binary source mask, without first
rasterizing its authoritative label onto the 512-pixel plane. A measured
coverage threshold of 0.33 is used for native-mask downscaling. It is clipped
to the attested C appearance-support envelope with only a one-pixel raster
tolerance, and then to the recipient specimen ROI. That tolerance does not
copy RGB or expand the appearance residual. The native C payload is geometry
only and supplies no RGB, so this path cannot introduce donor-background RGB
while better preserving thin-crack connectivity and thickness. After semantic
resampling, `D ⊆ F` is re-applied as a hard postcondition.

The runtime attestation proves that native C remains nonempty and bounded by
its approved appearance support; it does not claim byte-identical component
counts or thickness after resize and rotation. Those topology statistics are
calibration/QA measurements rather than a publication gate.

Local C patches use the exact
`synthesis.placement_transform.local_c_factor_patch_geometry` contract: a
0.33 area-resize threshold, a 0.45 rotation threshold, and a 256-pixel minimum
execution bucket for C in split `C_WITH_SURFACE` recipes (capped by the shorter
output dimension). These calibrated limits reduce raster thickening without
dilation; continuous RGB/alpha remains hard-zero outside the annotated
semantic union, so a larger execution canvas cannot copy donor background.
The nested policy is copied verbatim into each synthetic record and the run
summary, while `placement_geometry` reports its policy ID and minimum bucket
for compact audit.

The generator verifies one surface-atlas placement for every surface profile,
the split/coherent semantic contract, z-order, the actual parity-aware paste
center, the smallest covering ROI bucket, the allowed ROI-to-recipient-diameter
range, and native-C geometry/support attestations before publication.
Provenance records both the requested and realized center. These are synthesis
integrity checks; they are not additional EAFD factors or score inputs.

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

The native-resolution surface-atlas C mask is never an appearance source. It
only replaces C label geometry after the normalized appearance transform, and
is accepted only inside the attested C support tolerance and the recipient
specimen ROI. Any material disagreement fails closed rather than expanding C
into unannotated or background pixels.

When retained EAFD reaches the sealed recipient specimen boundary, only its
RGB residual receives an inner cosine feather. The default width is 1.5625% of
the shorter output dimension (16 pixels for 1024 x 1024). Factor masks and the
exact EAFD union are not eroded or redefined. After observation and feathering,
the final lossless 8-bit RGB is compared with the identically observed clean
background using CIE Lab Delta E 76. The post-seal visibility denominator
keeps every retained C pixel, while F/G/D are measured only in the
unfeathered specimen core because their boundary-band RGB was deliberately
attenuated by the renderer. The EAFD denominator is the union of full C and
the unfeathered F/G/D core. Every nonempty denominator must retain at least
80% support at Delta E >= 2.0, and each evaluated core must itself cover at
least 80% of its full retained mask. Otherwise the inject attempt is rejected
and deterministically retried. The pre-observation gate still measures the
full retained masks. This avoids treating a narrow intentional
surface-boundary taper as a failed atlas without allowing a mostly faded
surface label, and it continues to reject a rim-only C signal that has become
visually negligible. Full-mask and evaluated-core counts are both recorded in
the synthetic provenance.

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

## Prepare Frozen donors for v0.11

A fresh Frozen donor preparation is mandatory once after upgrading to v0.11.
Every v10 or earlier donor bank is rejected because v11 adds the attested
native-resolution C geometry payload. Generation also applies the new exact
semantic-pattern contract. Once the v11 bank has been built, it can be reused
for later generation runs unless the Frozen RGB/masks, annotation manifest,
preparation policy, or code contract changes.

Upgrading from 0.11.4 to 0.11.5 does not change the v11 donor-bank or Normal
background-manifest schemas, so valid existing prepared assets do not need to
be prepared again. Reinstall the updated package and rerun `generate` into a
new or empty output directory. The guided adjacent proposal changes the
synthesis namespace, so v0.11.4 partial output must not be mixed with v0.11.5
records.

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Frozen \
  --annotation-manifest /data/Raw_data/Frozen/EAFD_all_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v110/Frozen
```

This does not modify `Frozen`. It writes the validated raw manifest and the v11
asset bank under:

```text
/data/Raw_data/eafd_work_v110/Frozen/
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
v0.11. No new Normal preparation is required when its source RGB tree and
sealed ROI artifacts still occupy the same relative layout. Its existing work
directory name does not need to change; pass that manifest's actual path in
the generation command. The examples below use a v110 path only for a newly
prepared Normal bundle.

If no valid background manifest exists, create one:

```bash
eafd-raw-synth prepare-backgrounds \
  --raw-dir /data/Raw_data/Normal \
  --work-dir /data/Raw_data/eafd_work_v110/Normal
```

This command also leaves the Normal source directory unchanged.

## Generate a 1,000-image validation set

With the default configuration, synthesis uses `inject: 0.95` and
`no_injection: 0.05`. Thus approximately 5% of the deterministic schedule is
kept as clean negative data; setting injection to 1.0 is not required and is
not recommended for the initial training distribution.

```bash
eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v110/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v110/Frozen/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_frozen_v110_1000 \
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

The public default YAML exposes only controls that affect the v0.11 atlas or
local-C pipeline. Legacy local F/G/D patch-selection, multi-slot scale,
periphery, composite-patch, and tight-crop fields are intentionally omitted.
The resolver retains only the still-required historical compatibility values;
attempting to override one is a configuration error. The obsolete center-proxy
C/surface coupling fields were removed in 0.11.3 and must also be removed from
older copied configurations. Configuration schema version 4 remains current;
the v0.11 defaults add `retention_targets.semantic_pattern_probabilities`.

## Scale to 100,000 images

First review the 1,000-image validation set and its `run_summary.json`. For the
initial trusted 100,000-image training set, use Frozen donors only. Set:

```text
samples_per_background >= ceil(100000 / number_of_Normal_backgrounds)
```

For example, with exactly 115 Normal backgrounds, create
`/data/Raw_data/configs/v110_100k.yaml`:

```yaml
version: 4
synthesis:
  samples_per_background: 870
```

Then run:

```bash
eafd-raw-synth \
  --config /data/Raw_data/configs/v110_100k.yaml \
  generate \
  --background-manifest /data/Raw_data/eafd_work_v110/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v110/Frozen/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_frozen_v110_100000 \
  --start-index 0 \
  --count 100000
```

The same immutable config, background manifest, bank, and seed must be used for
all chunks if generation is split. Use disjoint `--start-index` ranges, ensure
`start_index + count` never exceeds capacity, and give each chunk a separate
empty output directory.

There is no automatic in-place resume or merge command. Before reusing a failed
prefix, verify contiguous indices, unique relative paths, all output hashes,
the background and donor manifests, and both recipe fingerprints against the
resolved continuation configuration. Continue with `--start-index` one past
the last verified record and a separate output directory. Keep each chunk's
manifest and execution provenance; a patched continuation must be identified
separately. Do not concatenate manifests without validating disjoint ranges
and paths, or reuse a chunk's `run_summary.json` as an aggregate summary.

## Optional Ambiguous donors

`Ambiguous` may be prepared into its own v11 bank and supplied by repeating
`--asset-bank`:

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Ambiguous \
  --annotation-manifest /data/Raw_data/Ambiguous/EAFD_all_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v110/Ambiguous
```

```bash
eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v110/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v110/Frozen/asset_bank \
  --asset-bank /data/Raw_data/eafd_work_v110/Ambiguous/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_mixed_v110_1000 \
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

Injection retry is deliberately two-stage. Attempts 0 through 15 retain the
weighted stochastic donor and strength stream. From attempt 16, a surface
target walks a target-seeded permutation of every eligible exact-pattern atlas,
without repetition until that pool is exhausted; a new cycle starts only when
retry budget remains. It uses the configured maximum residual strength for that
atlas only. The target factor set, geometry policy, Delta E gates, scoring,
mask-union rule, and local-C strength are unchanged. Per-sample provenance and
the run summary report when this recovery stage supplied the accepted sample.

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
eafd.factor_asset_bank.v11
eafd.synthetic_record.v11
eafd.synthesis_run_summary.v11
```

`run_summary.json` records requested and realized recipe/profile and exact
factor-pattern counts, background coverage, donor-bank identities,
atlas-placement alignment, native-C support clipping and clear-retry counts,
appearance support, exact-union sealing, retries, and output hashes. Inspect it
before promoting a generated dataset to training.
