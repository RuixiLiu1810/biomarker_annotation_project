import os
import time
from typing import Dict, List

import pandas as pd

from biomarker_transform import normalize_biomarkers, parse_biomarker_response


class AnnotationPipeline:
    def __init__(self, config: dict, annotator, checkpoint_store, logger):
        self.config = config
        self.annotator = annotator
        self.checkpoint_store = checkpoint_store
        self.logger = logger

    def run(self) -> Dict[str, int]:
        df = pd.read_csv(self.config["input_file"])
        abstract_column = self.config["abstract_column"]
        if abstract_column not in df.columns:
            raise ValueError(f"输入文件缺少列: {abstract_column}")

        resume = bool(self.config["run"]["resume"])
        processed_indices = self.checkpoint_store.load_processed_indices() if resume else set()
        if resume and processed_indices:
            self.logger.info("resume 模式启用，检测到 %s 条已处理输入记录", len(processed_indices))

        allowed_types = set(self.config["validation"]["allowed_types"])
        drop_sentence_outside = bool(self.config["validation"]["drop_if_sentence_not_in_abstract"])
        drop_empty_fields = bool(self.config["validation"]["drop_empty_fields"])
        save_every = int(self.config["run"]["save_every"])
        sleep_seconds = float(self.config["run"]["sleep_seconds"])

        counters = {
            "total_inputs": len(df),
            "processed_inputs": 0,
            "success_inputs": 0,
            "empty_abstract": 0,
            "api_failures": 0,
            "parse_failures": 0,
            "filtered_invalid": 0,
            "written_rows": 0,
        }

        training_buffer: List[dict] = []
        failure_buffer: List[dict] = []

        for source_row_id, abstract_value in enumerate(df[abstract_column]):
            if source_row_id in processed_indices:
                continue

            counters["processed_inputs"] += 1
            self.logger.info(
                "处理输入 %s/%s (source_row_id=%s)",
                counters["processed_inputs"],
                counters["total_inputs"],
                source_row_id,
            )

            abstract = str(abstract_value).strip() if not pd.isna(abstract_value) else ""
            if not abstract:
                counters["empty_abstract"] += 1
                continue

            api_result = self.annotator.annotate(abstract)
            if not api_result["success"]:
                counters["api_failures"] += 1
                failure_buffer.append(
                    {
                        "source_row_id": source_row_id,
                        "error_type": api_result.get("error_type", "api_failure"),
                        "error_detail": api_result.get("error_detail", ""),
                        "status_code": api_result.get("status_code", ""),
                        "retry_count": api_result.get("retry_count", 0),
                        "raw_excerpt": str(api_result.get("content", ""))[:500],
                    }
                )
                continue

            items, parse_error = parse_biomarker_response(str(api_result["content"]))
            if parse_error:
                counters["parse_failures"] += 1
                failure_buffer.append(
                    {
                        "source_row_id": source_row_id,
                        "error_type": "parse_failure",
                        "error_detail": parse_error,
                        "status_code": api_result.get("status_code", ""),
                        "retry_count": api_result.get("retry_count", 0),
                        "raw_excerpt": str(api_result.get("content", ""))[:500],
                    }
                )
                continue

            normalized_items, filtered_count = normalize_biomarkers(items, allowed_types, drop_empty_fields)
            counters["filtered_invalid"] += filtered_count

            valid_for_row = 0
            for biomarker in normalized_items:
                sentence = biomarker["sentence"]
                if drop_sentence_outside and sentence not in abstract:
                    counters["filtered_invalid"] += 1
                    continue
                training_buffer.append(
                    {
                        "source_row_id": source_row_id,
                        "text": sentence,
                        "biomarker": biomarker["name"],
                        "label": biomarker["type"],
                        "original_abstract": f"{abstract[:200]}...",
                        "api_retry_count": api_result.get("retry_count", 0),
                    }
                )
                valid_for_row += 1

            if valid_for_row > 0:
                counters["success_inputs"] += 1

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            if counters["processed_inputs"] % save_every == 0:
                counters["written_rows"] += self.checkpoint_store.append_training_rows(training_buffer)
                self.checkpoint_store.append_failure_rows(failure_buffer)
                training_buffer = []
                failure_buffer = []

        counters["written_rows"] += self.checkpoint_store.append_training_rows(training_buffer)
        self.checkpoint_store.append_failure_rows(failure_buffer)
        return counters


def summarize_label_distribution(output_file: str, logger) -> None:
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        logger.info("本次未生成训练样本。")
        return
    result_df = pd.read_csv(output_file)
    if "label" in result_df.columns and not result_df["label"].dropna().empty:
        logger.info("生物标志物类型分布:")
        print(result_df["label"].value_counts())
    else:
        logger.info("输出文件无有效 label 列数据。")
