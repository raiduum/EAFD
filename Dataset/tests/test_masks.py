from __future__ import annotations

import unittest

import numpy as np

from eafd_dataset.masks import (
    decode_mask_png,
    encode_mask_png,
    pack_semantic_bits,
    union_binary_masks,
    unpack_semantic_bits,
)
from eafd_dataset.randomization import _transform_mask


class MaskTests(unittest.TestCase):
    def test_semantic_bits_preserve_overlapping_classes_even_when_only_bit_zero_is_used(self):
        masks = {
            "first": np.asarray([[0, 1], [0, 1]], dtype=np.uint8),
            "second": np.asarray([[0, 1], [1, 0]], dtype=np.uint8),
        }
        packed = pack_semantic_bits(masks, ["first", "second"])
        decoded_png = decode_mask_png(encode_mask_png(packed))
        self.assertTrue(np.array_equal(decoded_png, packed))
        unpacked = unpack_semantic_bits(decoded_png, ["first", "second"])
        self.assertTrue(np.array_equal(unpacked["first"], masks["first"]))
        self.assertTrue(np.array_equal(unpacked["second"], masks["second"]))
        self.assertEqual(int(decoded_png[0, 1]), 3)
        union = union_binary_masks(masks, ["first", "second"])
        self.assertTrue(np.array_equal(union, decoded_png > 0))

    def test_binary_encoding_uses_only_zero_and_255(self):
        mask = np.asarray([[0, 1], [1, 0]], dtype=np.uint8)
        decoded = decode_mask_png(encode_mask_png(mask, binary=True))
        self.assertEqual(set(np.unique(decoded)), {0, 255})

    def test_semantic_geometry_uses_nearest_neighbor_without_soft_mask_growth(self):
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[60:68, 60:68] = 1
        transformed = _transform_mask(
            mask,
            {
                "rotation_deg": 17.0,
                "perspective_offsets": [[0.0, 0.0]] * 4,
                "crop_area_fraction": 1.0,
                "horizontal_flip": False,
                "vertical_flip": False,
            },
            texture_patch=False,
        )
        self.assertEqual(set(np.unique(transformed)), {0, 1})
        self.assertLessEqual(int(transformed.sum()), 72)
        self.assertGreaterEqual(int(transformed.sum()), 56)


if __name__ == "__main__":
    unittest.main()
