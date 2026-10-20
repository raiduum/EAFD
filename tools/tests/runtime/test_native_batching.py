"""Current training batching contracts on small artificial tensors."""
import hashlib
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Model/training"))
import data_030 as batching


@pytest.mark.parametrize("count,batch", [(17, 3), (22, 4), (24, 4)])
def test_global_sampler_covers_each_image_once_without_padding(count, batch):
    ranks = [batching.DisjointGlobalBatchSampler(range(count), 2, rank, batch,
                                               shuffle=True, seed=27) for rank in range(2)]
    for sampler in ranks:
        sampler.set_epoch(4)
    steps = [list(s) for s in ranks]
    assert len(steps[0]) == len(steps[1])
    first, second = ([i for step in row for i in step] for row in steps)
    assert not set(first) & set(second)
    assert sorted(first + second) == list(range(count))


def item(h, w, sid):
    return {"image": torch.full((1, h, w), .4), "feature_valid": torch.ones(1, h, w, dtype=torch.bool),
            "mask_target": torch.zeros(4, h, w), "mask_valid": torch.ones(4, h, w, dtype=torch.bool),
            "scores_target": torch.zeros(5), "scores_valid": torch.ones(5, dtype=torch.bool),
            "image_class": 1, "sample_id": sid}


def test_batch_padding_never_creates_valid_roi_or_labels():
    result = batching.collate_batched_whole_roi([item(9, 13, "a"), item(12, 8, "b")])
    assert result["image"].shape == (2, 1, 12, 13)
    assert result["spatial_shapes"].tolist() == [[9, 13], [12, 8]]
    assert not result["feature_valid"][0, :, 9:, :].any()
    assert not result["mask_valid"][1, :, :, 8:].any()
    assert result["sample_ids"] == ["a", "b"]


def test_checkpoint_byte_verifier_rejects_changed_bytes(tmp_path):
    path = (tmp_path / "checkpoint").resolve()
    path.write_bytes(b"verified fixture")
    ref = batching.raw_pin(path)
    assert ref["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(b"changed fixture!")
    with pytest.raises(ValueError, match="RAW_SHA_OR_BYTES_DIFFER"):
        batching.raw_pin(path, ref)
