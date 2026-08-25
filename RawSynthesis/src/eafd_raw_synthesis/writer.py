from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .constants import FACTORS, OVERALL_MASK
from .errors import RawSynthesisError
from .mask_io import save_binary_mask
from .utils import sha256_file, write_json_atomic


class AsyncRunWriter:
    def __init__(
        self,
        output_root: str | Path,
        *,
        workers: int,
        image_format: str,
        mask_polarity: str,
    ) -> None:
        self.destination = Path(output_root).resolve()
        if self.destination.exists():
            raise RawSynthesisError(
                f"output directory already exists; refusing to overwrite: {self.destination}"
            )
        self.temporary = self.destination.with_name(
            f".{self.destination.name}.tmp-{os.getpid()}"
        )
        self.temporary.mkdir(parents=True, exist_ok=False)
        (self.temporary / "images").mkdir()
        (self.temporary / "masks").mkdir()
        self.image_format = image_format.lower()
        self.mask_polarity = mask_polarity
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self.maximum_pending = max(2, int(workers) * 4)
        self.pending: deque[tuple[Future[dict[str, Any]], dict[str, Any]]] = deque()
        self.manifest_handle = (self.temporary / "synthetic_manifest.jsonl").open(
            "w", encoding="utf-8"
        )
        self.count = 0

    def _write_files(
        self,
        synthetic_id: str,
        rgb: np.ndarray,
        factor_masks: np.ndarray,
        total_mask: np.ndarray,
    ) -> dict[str, Any]:
        extension = "jpg" if self.image_format in {"jpg", "jpeg"} else "png"
        image_relative = Path("images") / f"{synthetic_id}.{extension}"
        image_path = self.temporary / image_relative
        image_uint8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        image = Image.fromarray(image_uint8, mode="RGB")
        if extension == "jpg":
            image.save(image_path, format="JPEG", quality=95, subsampling=0)
        else:
            image.save(image_path, format="PNG", compress_level=3)
        mask_paths: dict[str, str] = {}
        mask_hashes: dict[str, str] = {}
        for index, factor in enumerate(FACTORS):
            relative = Path("masks") / f"{synthetic_id}_{factor}.png"
            save_binary_mask(
                self.temporary / relative,
                factor_masks[index],
                polarity=self.mask_polarity,
            )
            mask_paths[factor] = relative.as_posix()
            mask_hashes[factor] = sha256_file(self.temporary / relative)
        total_relative = Path("masks") / f"{synthetic_id}_{OVERALL_MASK}.png"
        save_binary_mask(
            self.temporary / total_relative,
            total_mask,
            polarity=self.mask_polarity,
        )
        mask_paths[OVERALL_MASK] = total_relative.as_posix()
        mask_hashes[OVERALL_MASK] = sha256_file(self.temporary / total_relative)
        return {
            "image_path": image_relative.as_posix(),
            "image_sha256": sha256_file(image_path),
            "mask_paths": mask_paths,
            "mask_sha256": mask_hashes,
        }

    def _drain_one(self) -> None:
        future, record = self.pending.popleft()
        written = future.result()
        record.update(written)
        self.manifest_handle.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        self.count += 1

    def submit(
        self,
        *,
        record: dict[str, Any],
        rgb: np.ndarray,
        factor_masks: np.ndarray,
        total_mask: np.ndarray,
    ) -> None:
        future = self.executor.submit(
            self._write_files,
            record["synthetic_id"],
            np.array(rgb, copy=True),
            np.array(factor_masks, copy=True),
            np.array(total_mask, copy=True),
        )
        self.pending.append((future, record))
        if len(self.pending) >= self.maximum_pending:
            self._drain_one()

    def close(self, summary: dict[str, Any]) -> Path:
        try:
            while self.pending:
                self._drain_one()
            self.executor.shutdown(wait=True)
            self.manifest_handle.flush()
            os.fsync(self.manifest_handle.fileno())
            self.manifest_handle.close()
            final_summary = dict(summary)
            final_summary["written_sample_count"] = self.count
            write_json_atomic(self.temporary / "run_summary.json", final_summary)
            self.temporary.replace(self.destination)
            return self.destination
        except Exception:
            self.executor.shutdown(wait=False, cancel_futures=True)
            if not self.manifest_handle.closed:
                self.manifest_handle.close()
            failed = self.temporary.with_name(f"{self.temporary.name}.failed")
            if self.temporary.exists() and not failed.exists():
                self.temporary.replace(failed)
            raise

