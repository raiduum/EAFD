# Dataset-stage architecture

```mermaid
flowchart TD
    A["Raw image tree"] --> C["Index and exact mapping"]
    B["CSV or XLSX measurements"] --> C
    C --> D["Source manifest"]
    D --> E["Balanced scenario bank"]
    E --> F["Observation randomization"]
    F --> G["Synthetic images and manifest"]
    G --> H["Signal and distribution QC"]
```

The source manifest is the boundary between immutable observations and generated
artifacts. Future training and evaluation stages consume its public schema and
do not import the Dataset implementation.

Scenario sampling depends on `(master seed, view, scenario index)`, never on a
temperature or target label. Spatial texture/noise seeds additionally include
the opaque source UID. Worker count and iteration order therefore cannot change
the scenario or output ID.
