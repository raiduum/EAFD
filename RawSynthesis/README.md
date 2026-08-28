# EAFD RawSynthesis

`RawSynthesis` is a new, independent image-only synthesis pipeline. It does not
call or modify the legacy procedural generator in `Dataset/`. It learns no
labels from temperature, filenames, or experiment metadata. Those fields are
used only to pair files and preserve provenance.

## Input contract

Put every source photograph and all six RGB masks in one flat directory. A
complete sample contains one source image, five factor masks, and one overall
early-freeze-damage mask:

```text
-5_9_20(2).jpg
-5_9_20_paste_film_continuity_loss_Medium.png
-5_9_20_plate_layer_delamination_Low.png
-5_9_20_granulation_powdering_Medium.png
-5_9_20_connected_microcracks_Medium.png
-5_9_20_irregular_surface_loss_Medium.png
-5_9_20_early_frost_damage_area_Medium_Confirmed.png
```

The trailing upload collision marker, such as `(1)` or `(2)`, is removed only
from the canonical sample ID and retained as provenance. `Low`, `Medium`, and
`High` are annotation confidence, not damage severity. `Confirmed` and
`Not_Confirmed` are valid only on the overall mask.

Masks are strict RGB binary images:

- damage foreground: RGB `(0, 0, 0)`;
- background: RGB `(255, 255, 255)`;
- source and all masks must have identical dimensions after EXIF orientation;
- missing is never interpreted as empty;
- a present all-white mask is empty and creates no factor asset.

An image is a verified clean background only when all six supplied masks are
empty. Temperature is not used for this decision. Every technically valid Raw
image is also eligible as a synthesis background, including already damaged
images. Existing Raw masks are carried through and combined with injected masks.

## Pipeline

1. `index`: deterministically pair files and validate binary masks.
2. `build-assets`: cluster the original black pixels, estimate healthy local
   context, and store relative log-luminance/log-chroma damage changes, hard
   semantic planes, and a blend alpha. Overlapping factor masks become
   multi-factor assets so the same donor appearance is not injected repeatedly.
3. `generate`: choose every Raw image as a background, sample deterministic
   recipes, and composite fixed-size batches with PyTorch.
4. `write`: asynchronously write RGB images, five factor masks, the overall
   mask, replay recipes, provenance, and evidence results.

The GPU compositor transforms only tight ROI buckets. It does not allocate a
full output-sized sampling grid for every factor asset. RGB is accumulated in
linear color; semantic masks remain hard binary planes. Raw, injected, and final
visible masks are kept separate internally.

## Target-relative color harmonization

The compositor never pastes a donor's absolute RGB, brightness, white balance,
or saturation. For each damage asset it measures only the change from the
donor's estimated healthy surface:

```text
relative luminance = log(damaged luminance / healthy luminance)
relative chroma     = damaged log-chroma - healthy log-chroma
```

Those relative changes are reconstructed on the recipient background's own
linear-RGB luminance and chroma. The recipient therefore remains the color and
illumination reference, while the real damage morphology and its relative
darkening or discoloration are retained. Chroma is reduced toward neutral only
when necessary to prevent gamut clipping, and zero-alpha pixels remain exactly
the recipient background before observation augmentation.

Brightness, contrast, gamma, white-balance, blur, and noise augmentation is
applied afterward to the completed image as one global camera observation. It
therefore cannot create a donor/background color seam. Asset banks created by
the earlier absolute-residual format must be rebuilt; the harmonized format is
`eafd.factor_asset_bank.v2`.

## Installation

Install the PyTorch build that matches the server CUDA version first, then:

```bash
cd RawSynthesis
python -m pip install -e .
```

For a CPU-only functional check, install a CPU PyTorch build and pass
`--device cpu`. Production configuration requires CUDA by default.

## Commands

Inspect and index a flat folder:

```bash
eafd-raw-synth --config configs/default.yaml index \
  --raw-dir /data/eafd/raw_flat \
  --manifest /data/eafd/work/raw_manifest.json
```

Build reusable visual factor assets:

```bash
eafd-raw-synth --config configs/default.yaml build-assets \
  --manifest /data/eafd/work/raw_manifest.json \
  --output /data/eafd/work/asset_bank
```

Generate the complete configured training set:

```bash
eafd-raw-synth --config configs/default.yaml generate \
  --manifest /data/eafd/work/raw_manifest.json \
  --asset-bank /data/eafd/work/asset_bank \
  --output /data/eafd/generated/run_001
```

Or run all stages:

```bash
eafd-raw-synth --config configs/default.yaml run \
  --raw-dir /data/eafd/raw_flat \
  --work-dir /data/eafd/work/run_001 \
  --output /data/eafd/generated/run_001
```

The default count is `number of Raw images × samples_per_background`, so every
Raw image is used equally as a synthesis recipient. The factor bank uses every
mask that contains a valid visual component.

## Evidence contract

- `definite` recipes inject one or two connected-microcrack assets and at least
  one non-crack companion;
- `possible` recipes use non-crack factors without injecting a crack;
- a requested definite result is retried if the final visible crack fails the
  connected-component gate or its companion disappears;
- a failed definite result is written for review, never silently downgraded;
- final validation and test data are expected to be new real photographs and
  are not part of this synthesis pipeline.

The model-training input is RGB only. Masks are supervision outputs. Filename,
temperature, confidence, confirmation, donor identity, and recipes must never be
fed to the inference model.
