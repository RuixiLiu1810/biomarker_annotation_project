import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from biomarker_normalizer import (
    build_deepseek_normalize_mapping_from_csv,
    default_normalized_output_path,
    save_normalized_biomarker_csv,
)


def build_deepseek_normalize_mapping(
    training_csv: str,
    annotation_api_config: dict,
    api_key: str,
    logger,
    batch_size: int = 30,
    sleep_seconds: float = 0.0,
) -> Dict[str, str]:
    return build_deepseek_normalize_mapping_from_csv(
        training_csv=training_csv,
        annotation_api_config=annotation_api_config,
        api_key=api_key,
        logger=logger,
        batch_size=batch_size,
        sleep_seconds=sleep_seconds,
    )


def count_biomarkers_by_document(training_csv: str, normalize_mapping: Optional[Dict[str, str]] = None) -> List[Tuple[str, int]]:
    if not os.path.exists(training_csv) or os.path.getsize(training_csv) == 0:
        return []

    result_df = pd.read_csv(training_csv)
    if "biomarker" not in result_df.columns:
        raise ValueError("输出文件缺少列: biomarker")

    if "input_signature" in result_df.columns and "source_row_id" in result_df.columns:
        group_columns = ["input_signature", "source_row_id"]
    elif "source_row_id" in result_df.columns:
        group_columns = ["source_row_id"]
    elif "original_abstract" in result_df.columns:
        group_columns = ["original_abstract"]
    else:
        raise ValueError("输出文件缺少列: source_row_id 或 original_abstract")

    biomarker_counts: Dict[str, int] = {}
    grouped = result_df.groupby(group_columns, dropna=False)["biomarker"].agg(list).reset_index()

    for _, row in grouped.iterrows():
        unique_biomarkers = set()
        for biomarker in row["biomarker"]:
            if pd.isna(biomarker):
                continue
            name = str(biomarker).strip()
            if normalize_mapping:
                name = str(normalize_mapping.get(name, name)).strip()
            if name:
                unique_biomarkers.add(name)

        for biomarker in unique_biomarkers:
            biomarker_counts[biomarker] = biomarker_counts.get(biomarker, 0) + 1

    return sorted(biomarker_counts.items(), key=lambda item: item[1], reverse=True)


def _default_stats_output_path(training_csv: str) -> str:
    base, ext = os.path.splitext(training_csv)
    if ext.lower() == ".csv":
        return f"{base}.biomarker_stats.csv"
    return f"{training_csv}.biomarker_stats.csv"


def save_biomarker_stats_csv(sorted_counts: List[Tuple[str, int]], output_csv: str) -> str:
    output_path = os.path.abspath(output_csv)
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    stats_df = pd.DataFrame(sorted_counts, columns=["biomarker", "article_count"])
    stats_df.to_csv(output_path, index=False)
    return output_path


def log_top_biomarkers(
    training_csv: str,
    logger,
    top_n: int = 20,
    stats_output_csv: str = "",
    enable_deepseek_normalize: bool = False,
    annotation_api_config: Optional[dict] = None,
    api_key: str = "",
    normalize_batch_size: int = 30,
    normalize_sleep_seconds: float = 0.0,
    normalized_output_csv: str = "",
) -> List[Tuple[str, int]]:
    normalize_mapping: Dict[str, str] = {}
    stats_input_csv = training_csv
    if enable_deepseek_normalize:
        used_deepseek_mapping = False
        if annotation_api_config and api_key:
            try:
                normalize_mapping = build_deepseek_normalize_mapping(
                    training_csv=training_csv,
                    annotation_api_config=annotation_api_config,
                    api_key=api_key,
                    logger=logger,
                    batch_size=normalize_batch_size,
                    sleep_seconds=normalize_sleep_seconds,
                )
                logger.info("DeepSeek normalize完成，映射条数: %s", len(normalize_mapping))
                used_deepseek_mapping = True
            except Exception as exc:
                logger.warning("DeepSeek normalize失败，回退原值生成 normalized CSV: %s", exc)
        else:
            logger.warning("已启用DeepSeek normalize但缺少API配置或Key，将使用原值生成 normalized CSV。")

        try:
            normalized_csv_path = save_normalized_biomarker_csv(
                training_csv=training_csv,
                mapping=normalize_mapping,
                output_csv=normalized_output_csv.strip() if normalized_output_csv else default_normalized_output_path(training_csv),
            )
            stats_input_csv = normalized_csv_path
            if used_deepseek_mapping:
                logger.info("Normalized biomarker数据已写入: %s", normalized_csv_path)
            else:
                logger.info("DeepSeek映射不可用，已按原值写入 normalized CSV: %s", normalized_csv_path)
        except Exception as exc:
            logger.warning("normalized CSV生成失败，回退原始名称统计: %s", exc)

    sorted_counts = count_biomarkers_by_document(stats_input_csv)
    if not sorted_counts:
        logger.info("暂无可用 biomarker 频次统计数据。")
        return []

    output_path = save_biomarker_stats_csv(
        sorted_counts,
        stats_output_csv.strip() if stats_output_csv else _default_stats_output_path(training_csv),
    )
    logger.info("Biomarker统计结果已写入: %s", output_path)
    logger.info("Biomarker出现频次统计（按文章去重）Top %s:", top_n)
    for biomarker, count in sorted_counts[:top_n]:
        logger.info("%s: %s篇文章", biomarker, count)
    return sorted_counts
