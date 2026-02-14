import os
from typing import List, Optional, Set

import pandas as pd

OUTPUT_COLUMNS = ["source_row_id", "text", "biomarker", "label", "original_abstract", "api_retry_count", "input_signature"]
FAILURE_COLUMNS = ["source_row_id", "error_type", "error_detail", "status_code", "retry_count", "raw_excerpt", "input_signature"]
PROCESSED_COLUMNS = ["source_row_id", "status", "input_signature"]
FAILED_STATUSES = {"api_failure", "parse_failure"}


def _default_processed_checkpoint_path(output_file: str) -> str:
    base, ext = os.path.splitext(output_file)
    if ext.lower() == ".csv":
        return f"{base}.processed.csv"
    return f"{output_file}.processed.csv"


class CheckpointStore:
    def __init__(self, output_file: str, failure_file: str, logger, processed_file: str = ""):
        self.output_file = output_file
        self.failure_file = failure_file
        self.processed_file = processed_file.strip() if processed_file else _default_processed_checkpoint_path(output_file)
        self.logger = logger

    def load_processed_indices(self, input_signature: str = "", include_failed: bool = True) -> Set[int]:
        processed_indices = self._load_indices_from_processed_file(
            input_signature=input_signature,
            include_failed=include_failed,
        )
        if processed_indices is not None:
            return processed_indices

        training_indices = self._load_indices(self.output_file, input_signature=input_signature, label="训练输出")
        if include_failed:
            return training_indices | self._load_indices(self.failure_file, input_signature=input_signature, label="失败输出")
        return training_indices

    def load_failed_indices(self, input_signature: str = "") -> Set[int]:
        failed_indices = self._load_failed_indices_from_processed_file(input_signature=input_signature)
        if failed_indices is not None:
            return failed_indices
        return self._load_indices(self.failure_file, input_signature=input_signature, label="失败输出")

    def append_training_rows(self, rows: List[dict]) -> int:
        return self._append_rows(rows, self.output_file, OUTPUT_COLUMNS)

    def append_failure_rows(self, rows: List[dict]) -> int:
        return self._append_rows(rows, self.failure_file, FAILURE_COLUMNS)

    def append_processed_rows(self, rows: List[dict]) -> int:
        return self._append_rows(rows, self.processed_file, PROCESSED_COLUMNS)

    def _read_checkpoint(self, path: str, label: str) -> Optional[pd.DataFrame]:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return None
        try:
            return pd.read_csv(path)
        except Exception:
            self.logger.warning("无法读取%s中的 checkpoint，resume 将忽略该文件: %s", label, path)
            return None

    def _load_indices(self, path: str, input_signature: str, label: str) -> Set[int]:
        existing = self._read_checkpoint(path, label)
        if existing is None:
            return set()

        if "source_row_id" not in existing.columns:
            self.logger.warning("%s缺少 source_row_id，resume 将忽略该文件: %s", label, path)
            return set()

        filtered = existing
        if input_signature:
            if "input_signature" not in existing.columns:
                self.logger.warning("%s缺少 input_signature，为避免跨输入文件误跳过，resume 将忽略该文件: %s", label, path)
                return set()
            filtered = existing[existing["input_signature"].astype(str) == input_signature]

        indices = pd.to_numeric(filtered["source_row_id"], errors="coerce").dropna().astype(int)
        return set(indices.tolist())

    @staticmethod
    def _latest_status_snapshot(df: pd.DataFrame) -> pd.DataFrame:
        snapshot = df.copy()
        snapshot["_source_row_id_num"] = pd.to_numeric(snapshot["source_row_id"], errors="coerce")
        snapshot = snapshot.dropna(subset=["_source_row_id_num"])
        if snapshot.empty:
            return snapshot
        snapshot["_source_row_id_num"] = snapshot["_source_row_id_num"].astype(int)
        snapshot = snapshot.reset_index(drop=False).sort_values("index")
        snapshot = snapshot.drop_duplicates(subset=["_source_row_id_num"], keep="last")
        return snapshot

    def _load_indices_from_processed_file(self, input_signature: str, include_failed: bool) -> Optional[Set[int]]:
        processed = self._read_checkpoint(self.processed_file, "processed")
        if processed is None:
            return None
        if "source_row_id" not in processed.columns:
            self.logger.warning("processed checkpoint缺少 source_row_id，resume 将回退到旧checkpoint文件")
            return None

        filtered = processed
        if input_signature:
            if "input_signature" not in processed.columns:
                self.logger.warning(
                    "processed checkpoint缺少 input_signature，为避免跨输入文件误跳过，将回退到旧checkpoint文件"
                )
                return None
            filtered = processed[processed["input_signature"].astype(str) == input_signature]

        snapshot = self._latest_status_snapshot(filtered)
        if snapshot.empty:
            return set()

        if not include_failed:
            if "status" not in snapshot.columns:
                self.logger.warning("processed checkpoint缺少 status，无法区分失败状态，将回退到旧checkpoint文件")
                return None
            snapshot = snapshot[~snapshot["status"].astype(str).isin(FAILED_STATUSES)]

        return set(snapshot["_source_row_id_num"].astype(int).tolist())

    def _load_failed_indices_from_processed_file(self, input_signature: str) -> Optional[Set[int]]:
        processed = self._read_checkpoint(self.processed_file, "processed")
        if processed is None:
            return None
        if "source_row_id" not in processed.columns or "status" not in processed.columns:
            return None

        filtered = processed
        if input_signature:
            if "input_signature" not in processed.columns:
                return None
            filtered = processed[processed["input_signature"].astype(str) == input_signature]

        snapshot = self._latest_status_snapshot(filtered)
        if snapshot.empty:
            return set()
        failed_snapshot = snapshot[snapshot["status"].astype(str).isin(FAILED_STATUSES)]
        return set(failed_snapshot["_source_row_id_num"].astype(int).tolist())

    def _append_rows(self, rows: List[dict], path: str, columns: List[str]) -> int:
        if not rows:
            return 0

        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = ""
        frame = frame[columns]

        output_dir = os.path.dirname(os.path.abspath(path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        file_exists = os.path.exists(path) and os.path.getsize(path) > 0
        frame.to_csv(path, mode="a", index=False, header=not file_exists)
        return len(frame)
