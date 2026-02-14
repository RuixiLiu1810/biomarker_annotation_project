import os
import time
from typing import Dict, List

import pandas as pd

from deepseek_annotator import DeepSeekAnnotator


def _load_unique_biomarker_names(training_csv: str) -> List[str]:
    if not os.path.exists(training_csv) or os.path.getsize(training_csv) == 0:
        return []

    result_df = pd.read_csv(training_csv)
    if "biomarker" not in result_df.columns:
        raise ValueError("输出文件缺少列: biomarker")

    unique_names = set()
    for biomarker in result_df["biomarker"]:
        if pd.isna(biomarker):
            continue
        name = str(biomarker).strip()
        if name:
            unique_names.add(name)
    return sorted(unique_names)


def _chunk(items: List[str], size: int) -> List[List[str]]:
    chunk_size = max(1, int(size))
    return [items[index : index + chunk_size] for index in range(0, len(items), chunk_size)]


class DeepSeekBiomarkerNormalizer:
    def __init__(
        self,
        annotation_api_config: dict,
        api_key: str,
        logger,
        batch_size: int = 30,
        sleep_seconds: float = 0.0,
    ):
        self.annotator = DeepSeekAnnotator(annotation_api_config, api_key, logger)
        self.logger = logger
        self.batch_size = max(1, int(batch_size))
        self.sleep_seconds = max(0.0, float(sleep_seconds))

    def _normalize_batch(self, names: List[str], depth: int = 0) -> Dict[str, str]:
        result = self.annotator.normalize_biomarkers(names)
        if result.get("success"):
            return dict(result.get("mapping", {}))

        error_type = str(result.get("error_type", ""))
        error_detail = str(result.get("error_detail", ""))
        # normalize_parse_failed 常见于输出过长被截断，拆小批次重试
        if error_type == "normalize_parse_failed" and len(names) > 1:
            mid = max(1, len(names) // 2)
            self.logger.warning(
                "normalize解析失败，拆分批次重试 (size=%s -> %s + %s, depth=%s)",
                len(names),
                mid,
                len(names) - mid,
                depth,
            )
            left = self._normalize_batch(names[:mid], depth + 1)
            right = self._normalize_batch(names[mid:], depth + 1)
            merged = dict(left)
            merged.update(right)
            return merged

        raise ValueError(f"DeepSeek normalize失败: {error_type} {error_detail}".strip())

    def normalize(self, names: List[str]) -> Dict[str, str]:
        if not names:
            return {}

        mapping: Dict[str, str] = {}
        batches = _chunk(names, self.batch_size)
        total = len(batches)
        for index, batch in enumerate(batches, start=1):
            mapping.update(self._normalize_batch(batch))
            self.logger.info("DeepSeek normalize进度: %s/%s", index, total)
            if self.sleep_seconds > 0 and index < total:
                time.sleep(self.sleep_seconds)
        return mapping


def build_deepseek_normalize_mapping_from_csv(
    training_csv: str,
    annotation_api_config: dict,
    api_key: str,
    logger,
    batch_size: int = 30,
    sleep_seconds: float = 0.0,
) -> Dict[str, str]:
    unique_names = _load_unique_biomarker_names(training_csv)
    if not unique_names:
        return {}

    normalizer = DeepSeekBiomarkerNormalizer(
        annotation_api_config=annotation_api_config,
        api_key=api_key,
        logger=logger,
        batch_size=batch_size,
        sleep_seconds=sleep_seconds,
    )
    return normalizer.normalize(unique_names)


def default_normalized_output_path(training_csv: str) -> str:
    base, ext = os.path.splitext(training_csv)
    if ext.lower() == ".csv":
        return f"{base}.normalized.csv"
    return f"{training_csv}.normalized.csv"


def save_normalized_biomarker_csv(training_csv: str, mapping: Dict[str, str], output_csv: str = "") -> str:
    if not os.path.exists(training_csv) or os.path.getsize(training_csv) == 0:
        raise ValueError(f"输入文件不存在或为空: {training_csv}")

    result_df = pd.read_csv(training_csv)
    if "biomarker" not in result_df.columns:
        raise ValueError("输出文件缺少列: biomarker")

    def normalize_value(value):
        if pd.isna(value):
            return value
        original = str(value).strip()
        if not original:
            return original
        return str(mapping.get(original, original)).strip()

    result_df["biomarker"] = result_df["biomarker"].apply(normalize_value)

    output_path = os.path.abspath(output_csv.strip() if output_csv else default_normalized_output_path(training_csv))
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    return output_path
