# Dataset-stage architecture

```mermaid
flowchart TD
    A["Raw image tree"] --> C["Index and exact mapping"]
    B["CSV or XLSX measurements"] --> C
    C --> D["X-surface source manifest"]
    D --> E["Independent scenario banks"]
    E --> F["Damage and hard-negative assets"]
    F --> G["Observation randomization"]
    G --> H["RGB, factor masks, and ordered manifest"]
    H --> I["Morphology, signal, and distribution QC"]
```

The source manifest is the boundary between immutable observations and generated
artifacts. Exactly one configured primary exposed-surface view (`X` by default)
may enter synthesis; `Y` and `Y-L` remain auxiliary provenance. Missing or
duplicate primary surfaces are reported instead of substituted. Future training
and evaluation stages consume the public manifest schema and do not import the
Dataset implementation.

Morphology, hard-negative, substrate, and observation scenarios use separate
section hashes and seed namespaces. One morphology asset is reused across three
observation scenarios. Spatial child seeds additionally include the opaque source
UID. Temperature, target label, worker count, task completion order, and execution
settings cannot change the generation recipe, scenario, output ID, or bytes.
Observation RNG and IDs exclude substrate composition, while the final
hard-negative ID composes procedural and observation-confounder identities.

Workers own one source and all of its variants, so each source is hashed and
decoded once. Up to 16 worker processes publish atomic artifacts and source
checkpoint shards. The parent alone reduces shards in `source_uid` then
`variant_index` order and atomically publishes the canonical JSONL/CSV pair.
The in-flight bound covers both running futures and completed out-of-order
buffers; resume loads one committed shard at a time and verifies its digest.

Packed semantic masks describe full injected support. Binary factor and total
masks project that same transformed tensor onto the visible valid surface, so RGB
and masks share one geometry path and factor overlap is retained. Without a
known-negative source, the remainder of the source surface is unknown rather
than negative; `damage_supervision_valid` makes that boundary explicit. All mask
geometry uses nearest-neighbour transforms. Image-resampling fringes are handled
only inside staged QC and never expanded into semantic labels.
Lossless render-change and procedural-support masks preserve the minimal staged
evidence needed to recompute effect recall/leakage during run validation.

Image-level early-freeze evidence is derived from the final visible factor masks,
after valid-surface clipping and occlusion:

| Evidence level | Final visible evidence | `damage_classification_target` |
|---|---|---:|
| `definite` | At least one qualifying 8-connected microcrack component | `1` |
| `possible` | Non-crack factor mask(s), but no qualifying microcrack | `null` |
| `none` | No factor mask and a verified class-0 source | `0` |
| `unknown` | No factor mask and no verified negative source claim | `null` |

A failed `definite` intent takes precedence over visible companion factors: the
record is `unknown`/`review`, not `possible`, so quota loss cannot be hidden by a
silent downgrade.

The `connected_microcrack_gate_v1` maskability contract requires one component,
24 pixels at the 1024-pixel reference scale with an 8-pixel floor, and a
bounding-box diagonal covering at least 0.025 of the image diagonal. Damage
recipes declare their intended `evidence_level`: recipes containing `crack` are
`definite`, and all other damage recipes are `possible`. If post-transform
visibility makes a definite-intent component fail this gate, the sample becomes
`review`; it is not silently accepted as a definite positive or converted to a
clean negative. The rule never reuses the controlled-condition
`exposure_target` as an image observation label.
