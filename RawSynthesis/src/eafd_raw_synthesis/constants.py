from __future__ import annotations

FACTORS: tuple[str, ...] = ("C", "F", "G", "D")

OVERALL_MASK = "EAFD"
ALL_MASK_TYPES: tuple[str, ...] = (*FACTORS, OVERALL_MASK)

LEVELS: tuple[str, ...] = ("H", "M", "L")
LEVEL_MINIMUMS: dict[str, float] = {
    "H": 0.75,
    "M": 0.50,
    "L": 0.25,
}
OMISSION_THRESHOLD = 0.25

# Production specimen-area score knots. C remains detector-derived and is
# propagated separately after its visible geometry is validated.
AREA_KNOTS: dict[str, tuple[float, float, float, float]] = {
    "F": (0.18, 0.42, 0.525, 0.65),
    "G": (0.18, 0.425, 0.53, 0.65),
    "D": (0.07, 0.235, 0.34, 0.45),
}

AGGREGATE_COEFFICIENTS: dict[str, float] = {
    "intercept": -1.28,
    "C": 2.92,
    "F": 1.85,
    "G": 0.80,
    "D": 1.44,
    "C_F": 0.80,
    "C_G": 0.80,
}

C_GEOMETRY_POLICY: dict[str, int | float | str] = {
    "policy_id": "C_source_max_after_geometry_gate_v1",
    "connectivity": 8,
    "min_component_pixels_at_1024": 24,
    "min_component_pixels_floor": 8,
    "min_component_span_fraction_diagonal": 0.025,
    "min_components": 1,
}

# The annotation pipeline scores F/G/D against the smooth nominal specimen
# envelope produced by this fixed radial-boundary algorithm.  The synthesis
# tool regenerates the same ROI from the immutable RGB source instead of using
# the DINO scaffold's QA-only ``specimen_roi.png`` artifact.
SPECIMEN_ROI_POLICY: dict[str, int | float | str] = {
    "policy_id": "production_nominal_radial_ellipse_v1",
    "opencv_version": "4.13.0",
    "max_side": 512,
    "angle_count": 720,
    "radial_count": 120,
    "center_x_fraction": 0.500,
    "center_y_fraction": 0.505,
    "minimum_radius_fraction": 0.33,
    "maximum_radius_fraction": 0.49,
    "expected_radius_fraction": 0.44,
    "radius_penalty_weight": 0.40,
    "radius_penalty_scale_fraction": 0.10,
    "gaussian_sigma": 2.0,
    "median_filter_size": 15,
    "raw_resize_interpolation": "opencv_inter_nearest",
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
)
