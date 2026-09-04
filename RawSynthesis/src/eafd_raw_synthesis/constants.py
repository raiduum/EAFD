from __future__ import annotations

FACTORS: tuple[str, ...] = ("C", "F", "G", "D")

LABEL_CONSISTENCY_POLICY_ID = (
    "retry_inject_until_retention_appearance_atlas_and_c_surface_relation_v17"
)
SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID = (
    "deterministic_surface_atlas_permutation_cycle_max_strength_v1"
)
DECOMPOSED_C_SURFACE_RELATION_POLICY_ID = (
    "retained_decomposed_c_surface_relation_guided_proposal_v2"
)
DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID = (
    "uniform_then_actual_retained_surface_boundary_translation_postseal_core_preferred_v2"
)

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

# Independent legacy migration authorities for the production ROI seal.  The
# annotation manifest records the original image-only ROI implementation hash.
# DINO's QA ROI is pixel-identical to the production envelope for all current
# sources except these four raw-hash-bound, canonical-geometry exceptions.
SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256 = (
    "2aa84706b3429a47dcf4b39b6223ce9f9b3be213af0ec6d3299d0e97dd90ea2d"
)
SPECIMEN_ROI_DINO_EXCEPTION_CANONICAL_SHA256: dict[str, str] = {
    "68cf69960a1377fd0cc90902f618290f896d2bc223c5b582dc4ca56e86a77ed9": (
        "997ffd0eb9add953d6c149d88ff02e57672e5a65e322a6270e0390bfe703e469"
    ),
    "d5555583ddc3d933f0f38c8b43418e0e78f1439213a6353cf3937561b92890bd": (
        "e6981fa8ae2f3c81aa4b112145cfdd72ee0e5fdd5031637ed6dd24aefd130258"
    ),
    "40a7db5ff99491d3ce77a8e2dbd864b15fd0001e2756bc1909580802958de42e": (
        "3dadce6071b2f7f5785ea6dbef0fbf53108efe502f637f055eb491b8e69a3a79"
    ),
    "37734531ee8533aaea4e6f8b356261761a8c033af3b222e6326a835a5ca1c0e2": (
        "0009d98bad692d8cd5bbb11ca314cd26f16e96c42ae1982dfd2543fcd32c6b30"
    ),
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
)
