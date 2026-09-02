# EAFD Raw Synthesis

`eafd-raw-synth` builds deterministic synthetic RGB data from the current EAFD
four-factor masks. Version 0.8.1 retains the surface-majority target-factor
policy and adds a version-6 local-surface donor contract with bounded tight-crop
transfer while preserving
the clean-recipient/donor separation, deterministic round-robin schedule,
RGB/label consistency, bounded stochastic local-luminance auxiliary, and full
provenance introduced in version 0.6. Legacy five-factor names,
annotation-confidence labels, confirmation suffixes, and the
`definite/possible` C gate are not supported.

## Authoritative input contract

Every **donor** raw directory must contain an authoritative mask manifest. Use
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

A clean recipient directory such as `Normal` contains only RGB originals. It
is prepared with `prepare-backgrounds`, which seals a specimen ROI and explicit
zero-factor/clean provenance for each source without fabricating C/F/G/D/EAFD
mask files. Donor preparation and clean-background preparation are independent;
changing `--work-dir` never changes the role of an input dataset.
This is an explicit dataset-role declaration, not a claim that the program has
visually proved the absence of every possible defect. Synthetic records retain
that distinction as `source_declared_clean` and `source_clean_provenance`.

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

Validate Frozen and build its four-plane donor bank once:

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Frozen \
  --annotation-manifest /data/Raw_data/Frozen/EAFD_all_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v081/Frozen
```

Prepare source-only Normal RGB images once. This creates
`background_manifest.json` plus sealed ROI artifacts under the work directory;
it does not modify `Normal`:

```bash
eafd-raw-synth prepare-backgrounds \
  --raw-dir /data/Raw_data/Normal \
  --work-dir /data/Raw_data/eafd_work_v081/Normal
```

The background manifest records roots relative to its own location. Moving the
complete `Raw_data` layout (including `Normal` and its background work tree) to
Linux therefore does not require another prepare pass. Moving only one of those
trees breaks the declared layout and is rejected rather than silently reading
a different source.

Version 0.8.1 requires a newly built `eafd.factor_asset_bank.v6` donor bank.
Version-5 banks cannot be reused because version 6 changes the stored transfer
geometry, semantic-count attestations, and locality metadata. Rebuilding a
donor bank does not relabel or modify its authoritative masks. In contrast, an
existing `eafd.background_manifest.v1` Normal background bundle remains
compatible and may be referenced in place of the fresh
`eafd_work_v081/Normal` example above, provided its source RGB tree and sealed
ROI artifacts have not moved relative to the manifest.

Apply Frozen donor factors to Normal backgrounds:

```bash
eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v081/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v081/Frozen/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_frozen_v081_001 \
  --start-index 0 --count 1000
```

The `/data/...` command above is the default required-CUDA Linux path. For a
local Apple-silicon run, insert `--device mps` before `generate`; use
`--device cpu` only for a slower portable run.

To use both Frozen and Ambiguous donors, repeat `--asset-bank`. Run the shown
Ambiguous preparation command to build its required version-6 bank. Bank order
is semantically irrelevant and duplicate banks are rejected:

```bash
eafd-raw-synth prepare-donors \
  --raw-dir /data/Raw_data/Ambiguous \
  --annotation-manifest /data/Raw_data/Ambiguous/EAFD_ambiguous_mask_manifest.json \
  --work-dir /data/Raw_data/eafd_work_v081/Ambiguous

eafd-raw-synth generate \
  --background-manifest /data/Raw_data/eafd_work_v081/Normal/background_manifest.json \
  --asset-bank /data/Raw_data/eafd_work_v081/Frozen/asset_bank \
  --asset-bank /data/Raw_data/eafd_work_v081/Ambiguous/asset_bank \
  --output /data/Raw_data/synthetic_output/normal_mixed_v081_001 \
  --start-index 0 --count 1000
```

`prepare` remains a deprecated alias for `prepare-donors`. The legacy `run`
command remains available only for annotated same-dataset background/donor
runs; cross-dataset runs use the explicit preparation and `generate` commands
above.

`inject` recipes select one or more real C/F/G/D assets according to the fixed
retention profiles below. C is not treated as a universal physical prerequisite,
but most C-targeted recipes now require a retained F/G/D companion. The
`no_injection` mode changes only observation conditions; it does not force a
clean label when the background is already damaged. All final labels are
derived after compositing.

For each `inject` recipe, version 0.8.1 first chooses one retention profile using
the following defaults:

```text
C_ONLY             0.05
C_WITH_SURFACE     0.35
SURFACE_ONLY       0.60
```

The 5% `C_ONLY` share is an intentional minority used to retain valid isolated-C
examples; it is not evidence that C has been omitted or under-detected. For a
profile with surface damage, the target factor is selected with `F/G/D` weights
of `0.25/0.40/0.35`. These probabilities are renormalized only when a background
has no eligible non-self asset for a configured profile or factor; the realized
counts are written to `run_summary.json`. Surface-targeted sampling favors
semantically denser assets. Version 0.8.1 replaces the former four-by-512 fixed
geometry with a fixed-per-sample, multiscale ROI plan. `C_WITH_SURFACE` always
uses four placements: one factor-only C asset plus three F/G/D surface assets.
`SURFACE_ONLY` uses three or four surface placements, while `C_ONLY` uses one
or two C placements. The plan enforces a factor-specific minimum total nominal
placement-ROI area relative to the 1024-by-1024 output frame: 0.75 for F and G,
and 0.40 for D. Distinct surface centers must be separated by at least 0.18 in
normalized output-frame coordinates. Placement centers are sampled
from the recipient's sealed specimen ROI, with 35% of surface centers drawn from
its outer 25% radial band. In `C_WITH_SURFACE`, C is placed near one selected
surface center with probability 0.60 and is otherwise independently sampled.
The profile, target factor, placement count, and ROI-size plan are fixed for all
deterministic retry attempts of that sample, so a failed G attempt cannot
silently become an easier C or F sample. An attempt is accepted only when every
required factor has both nonempty injected support and nonempty final retained
support after scoring. Thus `C_WITH_SURFACE` requires both C and its selected
surface factor.

Surface donor selection is deliberately local. A primary F/G/D component is
ineligible for copy/paste when it covers more than 10% of its source specimen,
when its expanded source crop spans more than 50% of either source-image
dimension, or when its semantic support fills more than 25% of the expanded
source crop. After normalization, primary support must occupy at least 0.20
of the frame for F/G or 0.10 for D, and the maximum continuous primary-support
run on a normalized frame edge may not exceed 0.20.
Those specimen-scale or closed solid masks remain valid annotations, but
copying them as one patch would transfer the donor cylinder's circular edge or
a large closed sector into both RGB and the synthetic label. This locality gate
is included in the deterministic recipe fingerprint.

Eligible F/G/D assets use the version-6
`semantic_union_tight_crop_max2x_v1` transfer policy. Donor RGB appearance,
alpha, and all semantic planes receive the same square crop around their
semantic union with a four-pixel safety border, then the same resize into the
normalized frame. Enlargement is bounded to 2x. This removes unused
specimen-scale context without inventing or independently warping factor
geometry. C assets bypass this surface compaction step: their prepared tensor
and crop are retained identically (`zoom = 1`, full crop). Surface placement
slots also exclude C semantics, so a surface crop cannot enlarge an incidental
C plane. These payload and attestation changes are why every donor bank must be
rebuilt as version 6.

These profiles rebalance synthesized examples; they do not change the physical
label contract. Factor scores still use the same H/M/L bands and the same 0.25
retention cutoff, `D` remains a subset of `F`, and `EAFD` remains the exact union
of all retained `C/F/G/D` masks.

Recipient assignment is deterministic round-robin over `sample_id`-sorted
backgrounds. `samples_per_background` is the number of complete rounds and
therefore also sets capacity. With 115 Normal images and the default 10 rounds,
capacity is 1,150; `--count 1000` uses all 115 backgrounds either eight or nine
times instead of consuming one background in a block of 100. `start-index`
selects from the same absolute schedule, so batch size and partial runs do not
change recipient identity.

The default 5% `no_injection` share is the only intended source of empty-label
negatives on declared-clean Normal backgrounds. For an `inject` recipe, donor
selection and placement are retried deterministically until the fixed target
has nonempty injected support and remains nonempty after factor retention, and
the aggregate EAFD score also survives its threshold. The mode, retention
profile, and target are never silently downgraded. Exhausting the configured 32
attempts aborts the run with `INJECT_RETRY_EXHAUSTED` instead of publishing a
shortened or mislabeled dataset. Before observation augmentation, injected RGB
changes outside the final retained `EAFD == C | F | G | D` union are restored
from the untouched background. After global observation, the result is sealed
once more against the identically observed clean background, so contrast and
blur cannot leak a donor-dependent signal outside EAFD. Accepted attempt counts
and pre-observation and post-observation seal counts are recorded in each sample
and in `run_summary.json`.

Donor preparation always emits a primary-factor variant and emits an additional
composite variant only for locally intersecting companion components that pass
the configured overlap rule. Disconnected regions elsewhere in the same crop
cannot ride along. `C_ONLY` selects only C `factor_patch` assets;
`C_WITH_SURFACE` first prefers a C composite anchor already containing the
selected surface factor, then falls back to a C factor patch. Surface placement
slots choose between available factor and composite pools using the configured
composite probability (default 0.35), then select a weighted asset. Multi-factor
assets therefore do not gain accidental multiplicity merely by being indexed
under several factor names. D remains structurally contained in F. The
structural F copy in a primary-D-only variant is still a `factor_patch`; only a
qualifying expanded F or another local companion creates a `composite_patch`.
`maximum_assets_per_factor_per_source` caps the resulting base-plus-composite
records, not merely the number of candidate regions.

## Local luminance auxiliary signal

The donor's measured relative luminance/chroma remains the primary appearance
source. A separate, bounded auxiliary policy can additionally darken a subset
of synthetic EAFD regions in CIE L*. It is an appearance augmentation only: it
never creates a factor, changes C/F/G/D scores, changes H/M/L, or participates
in the EAFD union.

The operation order is fixed:

```text
donor appearance -> final mask/score retention -> restore injected RGB outside
retained EAFD -> local L* auxiliary -> global
brightness/contrast/gamma/white-balance/noise/blur -> final observed-background
seal outside retained EAFD
```

Only the exact final retained **injected** factor support is eligible. The local
severity field combines final factor scores with the factor-specific soft
alpha, so overlapping/high-score independent damage receives a stronger
request. Because D is contractually contained in F, F/D evidence is merged by
maximum before overlap is evaluated and is never counted twice. Donor
darkening already present is measured against the recipient background, and
additional darkening is limited so total pre-observation darkening never gains
more than 4.5 L* from this policy. Global observation still follows the local
cue, so illumination can attenuate or hide it; the final seal only restores
outside-EAFD pixels to their identically observed background values.

Defaults deliberately retain counterexamples: only 20% of L, 35% of M, and 50%
of H outputs are selected for reinforcement. Selected caps are sampled from
overlapping bounded ranges (`L: 0.25-1.50`, `M: 0.50-3.00`,
`H: 1.00-4.50 L*`). Selection, magnitude, and local-gamma unit draws use a
dedicated deterministic recipe seed and are recorded together with realized
effect statistics. Filenames, temperature, exposure time, and dataset folder
names are not inputs. The local-luminance policy by itself does not require a
donor-bank rebuild because it is a post-composite operation. The full policy remains part of the
output/provenance namespace, while a separate composition-sampling namespace
excludes this appearance-only policy. Consequently, enabled/disabled A/B runs
have distinct output identities but retain the same donor choices, geometry,
observation parameters and realized Gaussian-noise draws, masks, and scores for
each corresponding index.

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

Current contract schema IDs are:

```text
eafd.raw_manifest.v3
eafd.background_manifest.v1
eafd.factor_asset_bank.v6
eafd.synthetic_record.v7
eafd.synthesis_run_summary.v7
```

Version 0.8.1 requires `eafd.factor_asset_bank.v6` donor banks; every older
donor-bank schema, including version 5, is incompatible and must be rebuilt.
`eafd.background_manifest.v1` remains reusable, so a compatible Normal
background does not require re-preparation. Authoritative annotation manifests
and masks do not need to be relabeled. Synthetic records preserve
factor scores and levels, EAFD score and level, source-score snapshots,
specimen pixel count, scoring policy IDs, local-luminance selection and realized
L* statistics, selected retention profile and target factor, recipes, and file
hashes for replay and audit. Each placement identifies its donor dataset, bank,
source image, and source asset. The run summary stores the background manifest,
ordered donor-bank set, full effective configuration, seed, profile/target
aggregate statistics, local-luminance aggregate statistics, and stable
synthesis namespace. Raw
RGB, retained masks, sealed production ROI artifacts, DINO QA dependency
artifacts, and NPZ factor assets are hash-checked again when consumed.
Post-prepare mutation therefore fails instead of silently changing a run.
Canonical manifest content is used for provenance, so passing the same
background manifest by path or as a parsed object is identical. Execution-only
settings such as device, batch size, cache size, and writer count do not alter
synthetic IDs or recipe seeds.

For the version 0.8.1 migration, reinstall the package and run
`prepare-donors` for each donor dataset into a fresh work directory such as
`eafd_work_v081/Frozen` or `eafd_work_v081/Ambiguous`. Reuse an existing
version-1 Normal background manifest when its relative source/ROI bundle is
intact, or run `prepare-backgrounds` once when it is not. Then run `generate`
into a fresh output directory such as
`synthetic_output/normal_mixed_v081_001`. Do not overwrite an older prepared
donor bank or synthetic output; keeping each version immutable preserves replay
and auditability.
