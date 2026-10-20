"""CPU tensor smoke test only; no source data or trained checkpoint is used."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Model/training"))
from task_cnn_033 import TaskCNN033


def test_architecture_and_independent_output_shape():
    torch.set_num_threads(1)
    model = TaskCNN033((5.3907350237794, 2.3103150101911716,
                        2.3103150101911716, .7701050033970571)).eval()
    assert sum(p.numel() for p in model.parameters()) == 1425328
    assert all(p.dtype == torch.float32 for p in model.parameters())
    image = torch.full((1, 1, 64, 64), .5)
    roi = torch.ones_like(image, dtype=torch.bool)
    with torch.inference_mode():
        output = model(image, roi)
    assert output["mask_logits"].shape == (1, 4, 64, 64)
    assert output["scores"].shape == (1, 4)
    assert torch.isfinite(output["mask_logits"]).all()
