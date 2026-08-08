# EAFD Dataset stage

This directory is the complete boundary of the current project stage. It turns
laboratory images and measurement tables into traceable source manifests and
field-like synthetic images. It does **not** train or evaluate a model.

## What the first engine synthesizes

The engine does not invent or repaint source surface morphology—paste-film
discontinuity, scaling, granulation, microcracks, and irregular surface loss.
It randomizes how the visible source pixels are observed:

- perspective, rotation, crop, and phone distance;
- automatic concrete-surface ROI patches that usually remove the laboratory
  specimen boundary and white background;
- spatially non-uniform light, shadow, exposure, gamma, white balance, and
  vignetting;
- restrained wetness, dust, and partial foreground occlusion;
- defocus, motion blur, resolution loss, sensor noise, chromatic shift,
  sharpening, and JPEG compression.

It deliberately does not paint new cracks, scaling, or aggregates. Creating new
damage morphology requires reviewed masks/annotations and belongs to a later
Dataset substage. A crop can still omit a localized damaged region; until damage
masks exist, `generic_observability` describes only general surface visibility,
and `damage_evidence_status` remains `unknown_without_damage_mask`. This prevents
a visually plausible generator or generic image-QC score from silently becoming
the damage-label source.

Every view receives the same label-independent scenario bank. For example,
`scenario_0042` has the same scalar camera/light parameters for control and
freeze-exposed sources. Source-specific spatial fields use deterministic child
seeds so that noise textures are not pixel-identical.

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
`X` and `Y` are synthesis sources; `Y-L` is indexed as an auxiliary measurement
view and excluded from synthesis.

If one directory contains multiple files for the same logical key (for example
both `1X.jpg` and `1X.png`), all are quarantined by default. Set
`input.duplicate_policy: prefer_extension` only after confirming that the lower
priority file is a true derivative.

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
  -o data/runs/run-001

# Static visual QA and manifest/hash validation
eafd-dataset preview data/runs/run-001 -o data/runs/run-001/qc/preview.png
eafd-dataset validate data/runs/run-001
```

Use `--variants 2` for a smoke test before a large run. Existing outputs are not
overwritten unless `--overwrite` is explicit. `--resume` reuses only outputs that
are byte-identical to the deterministic scenario; a stale or altered file is
rejected to protect lineage integrity. `--resume` and `--overwrite` cannot be used
together.

## Full synthesis and cross-fit

`full_synthesis` uses every eligible real source. Those same originals cannot
then be described as an untouched independent test set. The source manifest
therefore assigns all time points and X/Y views of
`(series, temperature, specimen No.)` to one `split_group_id` and one fold.

For fold `k`, generate a leakage-safe training corpus with:

```bash
eafd-dataset -c configs/crossfit.yaml generate \
  --manifest data/runs/run-001/manifests/source.jsonl \
  --source-root /path/to/raw \
  --exclude-fold k \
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
├── mapping/
│   ├── ambiguous.csv
│   ├── unmatched.csv
│   ├── invalid.csv
│   └── metadata_issues.json
└── qc/
    ├── generation_summary.json
    └── validation_summary.json
```

JSONL is canonical; CSV is a review copy. Brightness and temperature are retained
as provenance/experimental metadata and never control randomization intensity.
`exposure_target` is only the controlled exposure-condition target, not an
independently confirmed damage label. `generic_observability` (`gradable` or
`ungradable`) is likewise not a damage-specific visibility judgment.

Synthetic records are streamed to individually atomic JSONL/CSV outputs instead
of being held as one in-memory list. Validation also streams record bodies,
retains uniqueness indexes for IDs and paths, and caps detailed issue examples at
1,000 while keeping complete issue counts.

## Test

From a source checkout, tests can run without installing the package:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

After `python -m pip install -e .`, the `PYTHONPATH=src` prefix is optional.
