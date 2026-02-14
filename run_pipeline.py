import argparse
import json
import logging
import os
from typing import Optional, Tuple

PIPELINE_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "pipeline_config.json")
DEFAULT_ANNOTATION_CONFIG_FILE = PIPELINE_CONFIG_FILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _load_pipeline_config(path: str) -> dict:
    config_path = os.path.abspath(path)
    with open(config_path, "r", encoding="utf-8") as config_file:
        raw_config = json.load(config_file)

    if isinstance(raw_config.get("pipeline"), dict):
        config = dict(raw_config["pipeline"])
        has_embedded_annotation = isinstance(raw_config.get("annotation"), dict)
    else:
        config = dict(raw_config)
        has_embedded_annotation = False

    config["_config_path"] = config_path
    config["_has_embedded_annotation"] = has_embedded_annotation
    config_dir = os.path.dirname(config_path)
    for key in ["annotation_config", "output_csv", "input_csv"]:
        value = config.get(key)
        if value and isinstance(value, str) and not os.path.isabs(value):
            config[key] = os.path.abspath(os.path.join(config_dir, value))
    return config


def _ensure_parent_dir(path: str) -> None:
    if not path:
        return
    output_dir = os.path.dirname(os.path.abspath(path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)


def _run_fetch_step(config: dict) -> Tuple[dict, str]:
    from pubmed_fetcher import fetch_abstracts_by_query, fill_abstracts_for_pmid_csv

    mode = config.get("fetch_mode", "pmid_csv")
    pubmed = config["pubmed"]
    email = pubmed["email"]
    _ensure_parent_dir(config["output_csv"])

    if mode == "query":
        result = fetch_abstracts_by_query(
            email=email,
            search_term=pubmed["search_term"],
            max_results=int(pubmed["max_results"]),
            output_file=config["output_csv"],
            batch_size=int(pubmed.get("batch_size", 100)),
            sleep_seconds=float(pubmed.get("sleep_seconds", 0.34)),
            request_max_retries=int(pubmed.get("request_max_retries", 2)),
            retry_backoff_seconds=float(pubmed.get("retry_backoff_seconds", 1.0)),
        )
        return result, config["output_csv"]

    if mode == "pmid_csv":
        result = fill_abstracts_for_pmid_csv(
            email=email,
            input_csv=config["input_csv"],
            output_csv=config["output_csv"],
            pmid_column=pubmed.get("pmid_column", "PMID"),
            abstract_column=pubmed.get("abstract_column", "Abstract"),
            fill_only_missing=bool(pubmed.get("fill_only_missing", True)),
            batch_size=int(pubmed.get("batch_size", 100)),
            sleep_seconds=float(pubmed.get("sleep_seconds", 0.34)),
            request_max_retries=int(pubmed.get("request_max_retries", 2)),
            retry_backoff_seconds=float(pubmed.get("retry_backoff_seconds", 1.0)),
        )
        return result, config["output_csv"]

    raise ValueError(f"不支持的 fetch_mode: {mode}")


def _existing_output_matches_current_input(annotation_config: dict, input_file_override: str = "") -> bool:
    from annotation_pipeline import _build_input_signature
    from checkpoint_store import CheckpointStore

    input_file = os.path.abspath(input_file_override) if input_file_override else annotation_config["input_file"]
    input_signature = _build_input_signature(input_file, annotation_config["abstract_column"])
    checkpoint_store = CheckpointStore(
        annotation_config["output_file"],
        annotation_config["failure_file"],
        logger,
        processed_file=annotation_config.get("processed_file", ""),
    )
    processed_indices = checkpoint_store.load_processed_indices(input_signature=input_signature, include_failed=True)
    return bool(processed_indices)


def _has_retryable_failures_for_current_input(annotation_config: dict, input_file_override: str = "") -> bool:
    from annotation_pipeline import _build_input_signature
    from checkpoint_store import CheckpointStore

    input_file = os.path.abspath(input_file_override) if input_file_override else annotation_config["input_file"]
    input_signature = _build_input_signature(input_file, annotation_config["abstract_column"])
    checkpoint_store = CheckpointStore(
        annotation_config["output_file"],
        annotation_config["failure_file"],
        logger,
        processed_file=annotation_config.get("processed_file", ""),
    )
    failed_indices = checkpoint_store.load_failed_indices(input_signature=input_signature)
    return bool(failed_indices)


def _run_annotation_step(annotation_config_path: str, input_file_override: str = "") -> None:
    from biomarker_stats import log_top_biomarkers
    from config_utils import load_config, resolve_api_key
    from valll import run_annotation

    annotation_config = load_config(annotation_config_path)
    stats_config = annotation_config.get("stats", {})
    stats_enabled = bool(stats_config.get("enabled", True))
    top_n = int(stats_config.get("top_n", 20))
    skip_if_output_exists = bool(stats_config.get("skip_annotation_if_output_exists", True))
    normalize_with_deepseek = bool(stats_config.get("normalize_with_deepseek", False))
    normalize_batch_size = int(stats_config.get("normalize_batch_size", 30))
    normalize_sleep_seconds = float(stats_config.get("normalize_sleep_seconds", 0.0))
    normalized_output_csv = str(stats_config.get("normalized_output_csv", "")).strip()
    _ensure_parent_dir(annotation_config["output_file"])
    _ensure_parent_dir(annotation_config["failure_file"])
    _ensure_parent_dir(annotation_config.get("processed_file", ""))
    if normalized_output_csv:
        _ensure_parent_dir(normalized_output_csv)

    output_file = annotation_config["output_file"]
    if skip_if_output_exists and os.path.exists(output_file) and os.path.getsize(output_file) > 0:
        if _existing_output_matches_current_input(annotation_config, input_file_override=input_file_override):
            run_config = annotation_config.get("run", {})
            should_retry_failures = bool(run_config.get("resume", False)) and bool(
                run_config.get("retry_failed_on_resume", False)
            )
            if should_retry_failures and _has_retryable_failures_for_current_input(
                annotation_config,
                input_file_override=input_file_override,
            ):
                logger.info("当前输入存在历史失败记录且已启用失败重试，不跳过 biomarker 标注")
            else:
                logger.info("检测到当前输入签名已有训练集，跳过 biomarker 标注: %s", output_file)
                if stats_enabled:
                    stats_api_key = ""
                    if normalize_with_deepseek:
                        try:
                            stats_api_key = resolve_api_key(annotation_config)
                        except Exception as exc:
                            logger.warning("DeepSeek normalize已启用但无法获取API Key，回退原始名称统计: %s", exc)
                    log_top_biomarkers(
                        output_file,
                        logger,
                        top_n=top_n,
                        enable_deepseek_normalize=normalize_with_deepseek and bool(stats_api_key),
                        annotation_api_config=annotation_config.get("api"),
                        api_key=stats_api_key,
                        normalize_batch_size=normalize_batch_size,
                        normalize_sleep_seconds=normalize_sleep_seconds,
                        normalized_output_csv=normalized_output_csv,
                    )
                else:
                    logger.info("已根据配置关闭 biomarker 频次统计。")
                return
        logger.info("检测到现有训练集但输入签名不匹配，继续执行 biomarker 标注: %s", output_file)

    counters, loaded_config = run_annotation(annotation_config_path, input_file_override=input_file_override)
    logger.info("标注完成: %s", counters)
    logger.info("训练集输出: %s", loaded_config["output_file"])


def _run_all_mode(config: dict) -> None:
    enable_fetch = bool(config.get("enable_fetch_abstract", True))
    enable_annotation = bool(config.get("enable_annotation", True))
    total_steps = 2

    if enable_fetch:
        logger.info("Step 1/%s: 开始抓取或回填 Abstract", total_steps)
        fetch_result, fetch_output = _run_fetch_step(config)
        logger.info("Abstract步骤完成: %s", fetch_result)
    else:
        fetch_output = ""
        logger.info("Step 1/%s: 跳过 Abstract 步骤", total_steps)

    annotation_config_path = _resolve_annotation_config("", config)
    if enable_annotation:
        logger.info("Step 2/%s: 开始 biomarker 标注", total_steps)
        _run_annotation_step(annotation_config_path, input_file_override=fetch_output)
    else:
        logger.info("Step 2/%s: 跳过 biomarker 标注", total_steps)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="统一入口：Abstract 抓取 + biomarker 标注")
    parser.add_argument(
        "--mode",
        choices=["all", "fetch", "annotate"],
        default="all",
        help="all=抓取+标注，fetch=仅抓取，annotate=仅标注",
    )
    parser.add_argument(
        "--pipeline-config",
        default=PIPELINE_CONFIG_FILE,
        help="pipeline 配置文件路径（默认: pipeline_config.json）",
    )
    parser.add_argument(
        "--annotation-config",
        default="",
        help="标注配置文件路径。为空时优先使用 pipeline 配置中的 annotation 或 annotation_config",
    )
    parser.add_argument(
        "--input-csv",
        default="",
        help="仅 annotate 模式有效。覆盖标注输入文件路径",
    )
    return parser


def _resolve_annotation_config(
    cli_annotation_config: str,
    pipeline_config: Optional[dict],
) -> str:
    if cli_annotation_config:
        return os.path.abspath(cli_annotation_config)
    if pipeline_config:
        if pipeline_config.get("_has_embedded_annotation"):
            return pipeline_config["_config_path"]
        if pipeline_config.get("annotation_config"):
            return pipeline_config["annotation_config"]
    return os.path.abspath(DEFAULT_ANNOTATION_CONFIG_FILE)


def main() -> None:
    args = _build_parser().parse_args()

    config: Optional[dict] = None
    if args.mode in {"all", "fetch"}:
        config = _load_pipeline_config(args.pipeline_config)
    elif not args.annotation_config and os.path.exists(args.pipeline_config):
        config = _load_pipeline_config(args.pipeline_config)

    if args.mode == "fetch":
        if config is None:
            raise ValueError("fetch 模式需要有效的 pipeline 配置文件")
        logger.info("Step 1/1: 开始抓取或回填 Abstract")
        fetch_result, _ = _run_fetch_step(config)
        logger.info("Abstract步骤完成: %s", fetch_result)
        return

    if args.mode == "annotate":
        annotation_config = _resolve_annotation_config(args.annotation_config, config)
        input_file_override = os.path.abspath(args.input_csv) if args.input_csv else ""
        logger.info("Step 1/1: 开始 biomarker 标注")
        _run_annotation_step(annotation_config, input_file_override=input_file_override)
        return

    if config is None:
        raise ValueError("all 模式需要有效的 pipeline 配置文件")
    _run_all_mode(config)


if __name__ == "__main__":
    main()
