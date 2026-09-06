from __future__ import annotations

import json
import os
import traceback
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .constants import FACTORS, LEVELS, OVERALL_MASK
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
        run_context: dict[str, Any] | None = None,
    ) -> None:
        self.run_context = (
            json.loads(json.dumps(run_context)) if run_context is not None else None
        )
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
        if self.run_context is not None:
            write_json_atomic(self.temporary / "run_context.json", self.run_context)
        self.image_format = image_format.lower()
        self.mask_polarity = mask_polarity
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self.maximum_pending = max(2, int(workers) * 4)
        self.pending: deque[tuple[Future[dict[str, Any]], dict[str, Any]]] = deque()
        self.manifest_handle = (self.temporary / "synthetic_manifest.jsonl").open(
            "w", encoding="utf-8"
        )
        self.count = 0
        self._aborted = False

    def _write_files(
        self,
        synthetic_id: str,
        synthesis_mode: str | None,
        rgb: np.ndarray,
        factor_masks: np.ndarray,
        factor_levels: dict[str, str | None],
        total_mask: np.ndarray,
        total_level: str | None,
    ) -> dict[str, Any]:
        masks = np.asarray(factor_masks, dtype=bool)
        total = np.asarray(total_mask, dtype=bool)
        if masks.ndim != 3 or masks.shape[0] != len(FACTORS):
            raise RawSynthesisError(
                f"factor masks must have shape (4, H, W): {synthetic_id}"
            )
        if total.ndim != 2 or masks.shape[1:] != total.shape:
            raise RawSynthesisError(
                f"factor and EAFD mask dimensions differ: {synthetic_id}"
            )
        rgb_values = np.asarray(rgb)
        if (
            rgb_values.ndim != 3
            or rgb_values.shape[2] != 3
            or rgb_values.shape[:2] != total.shape
        ):
            raise RawSynthesisError(
                f"RGB and mask dimensions differ: {synthetic_id}"
            )
        if set(factor_levels) != set(FACTORS):
            raise RawSynthesisError(
                f"factor levels must define exactly C/F/G/D: {synthetic_id}"
            )
        for index, factor in enumerate(FACTORS):
            level = factor_levels[factor]
            if level is not None and level not in LEVELS:
                raise RawSynthesisError(
                    f"invalid {factor} level {level!r}: {synthetic_id}"
                )
            nonempty = bool(masks[index].any())
            if level is None and nonempty:
                raise RawSynthesisError(
                    f"subthreshold {factor} mask is nonempty: {synthetic_id}"
                )
            if level is not None and not nonempty:
                raise RawSynthesisError(
                    f"retained {factor} mask is empty: {synthetic_id}"
                )
        if total_level is not None and total_level not in LEVELS:
            raise RawSynthesisError(
                f"invalid EAFD level {total_level!r}: {synthetic_id}"
            )
        if synthesis_mode not in {"inject", "no_injection"}:
            raise RawSynthesisError(
                f"invalid or missing synthesis mode {synthesis_mode!r}: "
                f"{synthetic_id}"
            )
        if synthesis_mode == "inject" and total_level is None:
            raise RawSynthesisError(
                f"inject sample has no retained EAFD: {synthetic_id}"
            )
        if np.any(masks[3] & ~masks[1]):
            raise RawSynthesisError(f"D is not a subset of F: {synthetic_id}")
        exact_union = masks.any(axis=0)
        if not np.array_equal(exact_union, total):
            raise RawSynthesisError(f"EAFD is not the exact factor union: {synthetic_id}")
        if total_level is None and exact_union.any():
            raise RawSynthesisError(
                f"subthreshold EAFD mask is nonempty: {synthetic_id}"
            )
        if total_level is not None and not exact_union.any():
            raise RawSynthesisError(f"retained EAFD mask is empty: {synthetic_id}")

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
        mask_status: dict[str, str] = {}
        for index, factor in enumerate(FACTORS):
            level = factor_levels[factor]
            if level is None:
                mask_status[factor] = "omitted_below_0.25"
                continue
            relative = Path("masks") / f"{synthetic_id}_{factor}_{level}.png"
            save_binary_mask(
                self.temporary / relative,
                masks[index],
                polarity=self.mask_polarity,
            )
            mask_paths[factor] = relative.as_posix()
            mask_hashes[factor] = sha256_file(self.temporary / relative)
            mask_status[factor] = "emitted"
        if total_level is None:
            mask_status[OVERALL_MASK] = "omitted_below_0.25"
        else:
            total_relative = (
                Path("masks") / f"{synthetic_id}_{OVERALL_MASK}_{total_level}.png"
            )
            save_binary_mask(
                self.temporary / total_relative,
                total,
                polarity=self.mask_polarity,
            )
            mask_paths[OVERALL_MASK] = total_relative.as_posix()
            mask_hashes[OVERALL_MASK] = sha256_file(self.temporary / total_relative)
            mask_status[OVERALL_MASK] = "emitted"
        return {
            "image_path": image_relative.as_posix(),
            "image_sha256": sha256_file(image_path),
            "mask_paths": mask_paths,
            "mask_sha256": mask_hashes,
            "mask_status": mask_status,
        }

    def _drain_one(self) -> None:
        future, record = self.pending[0]
        written = future.result()
        record.update(written)
        self.manifest_handle.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        self.pending.popleft()
        self.count += 1

    def submit(
        self,
        *,
        record: dict[str, Any],
        rgb: np.ndarray,
        factor_masks: np.ndarray,
        factor_levels: dict[str, str | None],
        total_mask: np.ndarray,
        total_level: str | None,
    ) -> None:
        future = self.executor.submit(
            self._write_files,
            record["synthetic_id"],
            record.get("synthesis_mode"),
            np.array(rgb, copy=True),
            np.array(factor_masks, copy=True),
            dict(factor_levels),
            np.array(total_mask, copy=True),
            total_level,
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
        except Exception as error:
            self.abort(error=error)
            raise

    def abort(
        self,
        *,
        error: BaseException | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Close resources and preserve an incomplete run for diagnosis."""
        if self._aborted:
            return
        self._aborted = True
        cleanup_errors: list[BaseException] = []
        # Earlier versions closed the manifest without draining the bounded
        # async queue.  A later synthesis failure could therefore make the
        # recoverable manifest lag up to ``maximum_pending - 1`` completely
        # written samples.  Preserve the longest successful in-order prefix;
        # never append a record after the first failed file future.
        try:
            self.executor.shutdown(wait=True, cancel_futures=False)
        except Exception as cleanup_error:
            cleanup_errors.append(cleanup_error)
        while self.pending:
            try:
                self._drain_one()
            except Exception as cleanup_error:
                cleanup_errors.append(cleanup_error)
                for future, _record in self.pending:
                    future.cancel()
                self.pending.clear()
                break
        manifest_synced = self.manifest_handle.closed
        if not self.manifest_handle.closed:
            try:
                self.manifest_handle.flush()
                os.fsync(self.manifest_handle.fileno())
                manifest_synced = True
            except Exception as cleanup_error:
                cleanup_errors.append(cleanup_error)
            finally:
                try:
                    self.manifest_handle.close()
                except Exception as cleanup_error:
                    cleanup_errors.append(cleanup_error)
        if error is None and cleanup_errors:
            error = cleanup_errors[0]
        # Diagnostic persistence is best effort: a full disk or malformed extra
        # payload must never replace the original generation/write exception.
        try:
            failure: dict[str, Any] = {
                "schema_version": "eafd.synthesis_run_failure.v1",
                "written_sample_count": self.count,
                "manifest_synced": manifest_synced,
                "run_context": self.run_context,
                "context": context or {},
                "error": None,
                "cleanup_errors": [
                    {"type": type(item).__name__, "message": str(item)}
                    for item in cleanup_errors
                ],
            }
            if error is not None:
                failure["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": "".join(
                        traceback.format_exception(type(error), error, error.__traceback__)
                    ),
                }
                diagnostics = getattr(error, "diagnostics", None)
                if diagnostics is not None:
                    failure["error"]["diagnostics"] = diagnostics
            write_json_atomic(self.temporary / "failure.json", failure)
        except Exception:
            pass
        failed = self.temporary.with_name(f"{self.temporary.name}.failed")
        try:
            if self.temporary.exists() and not failed.exists():
                self.temporary.replace(failed)
        except Exception:
            if error is None:
                raise
