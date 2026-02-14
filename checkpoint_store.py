import os
from typing import List, Set

import pandas as pd

OUTPUT_COLUMNS = ["source_row_id", "text", "biomarker", "label", "original_abstract", "api_retry_count"]
FAILURE_COLUMNS = ["source_row_id", "error_type", "error_detail", "status_code", "retry_count", "raw_excerpt"]


class CheckpointStore:
    def __init__(self, output_file: str, failure_file: str, logger):
        self.output_file = output_file
        self.failure_file = failure_file
        self.logger = logger

    def load_processed_indices(self) -> Set[int]:
        if not os.path.exists(self.output_file) or os.path.getsize(self.output_file) == 0:
            return set()
        try:
            existing = pd.read_csv(self.output_file, usecols=["source_row_id"])
            return set(existing["source_row_id"].dropna().astype(int).tolist())
        except Exception:
            self.logger.warning("无法从现有输出读取 source_row_id，resume 将从头处理。")
            return set()

    def append_training_rows(self, rows: List[dict]) -> int:
        return self._append_rows(rows, self.output_file, OUTPUT_COLUMNS)

    def append_failure_rows(self, rows: List[dict]) -> int:
        return self._append_rows(rows, self.failure_file, FAILURE_COLUMNS)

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
