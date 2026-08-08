# Dataset-stage architecture

```mermaid
flowchart TD
    A["Raw image tree"] --> C["Index and exact mapping"]
    B["CSV or XLSX measurements"] --> C
    C --> D["Source manifest"]
    D --> E["Independent scenario banks"]
    E --> F["Damage and hard-negative assets"]
    F --> G["Observation randomization"]
    G --> H["Images, masks, and ordered manifest"]
    H --> I["Morphology, signal, and distribution QC"]
```

The source manifest is the boundary between immutable observations and generated
artifacts. Future training and evaluation stages consume its public schema and
do not import the Dataset implementation.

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

Semantic masks describe injected pixels only. Without a reviewed source mask,
the remainder of the source surface is unknown rather than negative.
They use nearest-neighbour transforms; image-resampling fringes are handled only
inside staged QC and never expanded into semantic labels.
Lossless render-change and procedural-support masks preserve the minimal staged
evidence needed to recompute effect recall/leakage during run validation.
