import hashlib
import os
import re
import time
from typing import Dict, List

import pandas as pd

from biomarker_transform import normalize_biomarkers, parse_biomarker_response


def _is_invalid_abstract(abstract: str) -> bool:
    cleaned = abstract.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if lowered == "[no abstract available]":
        return True
    if lowered.startswith("[error:"):
        return True
    return False


def _build_input_signature(input_file: str, abstract_column: str) -> str:
    abs_input_file = os.path.abspath(input_file)
    try:
        stat = os.stat(abs_input_file)
        signature_source = f"{abs_input_file}|{abstract_column}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        signature_source = f"{abs_input_file}|{abstract_column}"
    return hashlib.sha256(signature_source.encode("utf-8")).hexdigest()


def _normalize_text_for_match(text: str) -> str:
    lowered = text.lower()
    return re.sub(r"\s+", " ", lowered).strip()


def _sentence_matches_abstract(sentence: str, abstract: str) -> bool:
    sentence_clean = sentence.strip()
    abstract_clean = abstract.strip()
    if not sentence_clean:
        return False
    if sentence_clean in abstract_clean:
        return True

    normalized_sentence = _normalize_text_for_match(sentence_clean)
    normalized_abstract = _normalize_text_for_match(abstract_clean)
    if normalized_sentence and normalized_sentence in normalized_abstract:
        return True

    compact_sentence = re.sub(r"[^\w]+", "", normalized_sentence)
    compact_abstract = re.sub(r"[^\w]+", "", normalized_abstract)
    return bool(compact_sentence and compact_sentence in compact_abstract)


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

        input_signature = _build_input_signature(self.config["input_file"], abstract_column)
        resume = bool(self.config["run"]["resume"])
        retry_failed_on_resume = bool(self.config["run"].get("retry_failed_on_resume", False))
        processed_indices = set()
        failed_indices = set()
        if resume:
            if retry_failed_on_resume:
                processed_indices = self.checkpoint_store.load_processed_indices(
                    input_signature=input_signature,
                    include_failed=False,
                )
                failed_indices = self.checkpoint_store.load_failed_indices(input_signature=input_signature)
                if processed_indices:
                    self.logger.info(
                        "resume 模式启用，检测到 %s 条已完成输入记录（失败记录将重试）",
                        len(processed_indices),
                    )
                if failed_indices:
                    self.logger.info("resume 模式将重试 %s 条历史失败记录", len(failed_indices))
            else:
                processed_indices = self.checkpoint_store.load_processed_indices(
                    input_signature=input_signature,
                    include_failed=True,
                )
                if processed_indices:
                    self.logger.info(
                        "resume 模式启用，检测到 %s 条已处理输入记录（包含历史失败）",
                        len(processed_indices),
                    )
        skipped_indices = processed_indices

        allowed_types = set(self.config["validation"]["allowed_types"])
        drop_sentence_outside = bool(self.config["validation"]["drop_if_sentence_not_in_abstract"])
        drop_empty_fields = bool(self.config["validation"]["drop_empty_fields"])
        save_every = int(self.config["run"]["save_every"])
        sleep_seconds = float(self.config["run"]["sleep_seconds"])

        counters = {
            "total_inputs": len(df),
            "processed_inputs": 0,
            "success_inputs": 0,
            "skipped_resume": 0,
            "empty_abstract": 0,
            "api_failures": 0,
            "parse_failures": 0,
            "filtered_invalid": 0,
            "written_rows": 0,
        }

        training_buffer: List[dict] = []
        failure_buffer: List[dict] = []
        processed_buffer: List[dict] = []

        def flush_buffers() -> None:
            counters["written_rows"] += self.checkpoint_store.append_training_rows(training_buffer)
            self.checkpoint_store.append_failure_rows(failure_buffer)
            self.checkpoint_store.append_processed_rows(processed_buffer)
            training_buffer.clear()
            failure_buffer.clear()
            processed_buffer.clear()

        def mark_processed(source_row_id: int, status: str) -> None:
            processed_buffer.append(
                {
                    "source_row_id": source_row_id,
                    "status": status,
                    "input_signature": input_signature,
                }
            )

        def flush_if_needed() -> None:
            if counters["processed_inputs"] > 0 and counters["processed_inputs"] % save_every == 0:
                flush_buffers()

        for source_row_id, abstract_value in enumerate(df[abstract_column]):
            if source_row_id in skipped_indices:
                counters["skipped_resume"] += 1
                continue

            counters["processed_inputs"] += 1
            self.logger.info(
                "处理输入 %s/%s (source_row_id=%s)",
                counters["processed_inputs"],
                counters["total_inputs"],
                source_row_id,
            )

            abstract = str(abstract_value).strip() if not pd.isna(abstract_value) else ""
            if _is_invalid_abstract(abstract):
                counters["empty_abstract"] += 1
                mark_processed(source_row_id, "empty_abstract")
                flush_if_needed()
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
                        "input_signature": input_signature,
                    }
                )
                mark_processed(source_row_id, "api_failure")
                flush_if_needed()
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
                        "input_signature": input_signature,
                    }
                )
                mark_processed(source_row_id, "parse_failure")
                flush_if_needed()
                continue

            normalized_items, filtered_count = normalize_biomarkers(items, allowed_types, drop_empty_fields)
            counters["filtered_invalid"] += filtered_count

            valid_for_row = 0
            for biomarker in normalized_items:
                sentence = biomarker["sentence"]
                if drop_sentence_outside and not _sentence_matches_abstract(sentence, abstract):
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
                        "input_signature": input_signature,
                    }
                )
                valid_for_row += 1

            if valid_for_row > 0:
                counters["success_inputs"] += 1
                mark_processed(source_row_id, "success")
            else:
                mark_processed(source_row_id, "no_valid_biomarker")

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            flush_if_needed()

        flush_buffers()
        return counters


def summarize_label_distribution(output_file: str, logger) -> None:
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        logger.info("本次未生成训练样本。")
        return
    result_df = pd.read_csv(output_file)
    if "label" in result_df.columns and not result_df["label"].dropna().empty:
        logger.info("生物标志物类型分布:")
        label_counts = result_df["label"].value_counts()
        for label, count in label_counts.items():
            logger.info("%s: %s", label, count)
    else:
        logger.info("输出文件无有效 label 列数据。")
