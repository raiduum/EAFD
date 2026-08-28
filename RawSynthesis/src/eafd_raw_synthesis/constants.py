from __future__ import annotations

FACTORS: tuple[str, ...] = (
    "paste_film_continuity_loss",
    "plate_layer_delamination",
    "granulation_powdering",
    "connected_microcracks",
    "irregular_surface_loss",
)

OVERALL_MASK = "early_frost_damage_area"
ALL_MASK_TYPES: tuple[str, ...] = (*FACTORS, OVERALL_MASK)
NONCRACK_FACTORS: tuple[str, ...] = tuple(
    factor for factor in FACTORS if factor != "connected_microcracks"
)

CONFIDENCE_VALUES: tuple[str, ...] = ("low", "medium", "high")
CONFIDENCE_WEIGHTS: dict[str, float] = {
    "low": 0.45,
    "medium": 0.75,
    "high": 1.0,
}
CONFIRMATION_VALUES: tuple[str, ...] = ("confirmed", "not_confirmed")

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
)

