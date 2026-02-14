import logging
import os

from annotation_pipeline import AnnotationPipeline
from biomarker_stats import log_top_biomarkers
from checkpoint_store import CheckpointStore
from config_utils import load_config, resolve_api_key, validate_config
from deepseek_annotator import DeepSeekAnnotator

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "pipeline_config.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_annotation(config_path: str = CONFIG_FILE, input_file_override: str = ""):
    try:
        config = load_config(config_path)
        if input_file_override:
            config["input_file"] = os.path.abspath(input_file_override)
        validate_config(config)
        api_key = resolve_api_key(config)
    except Exception as exc:
        logger.error("启动失败: %s", exc)
        raise SystemExit(1) from exc

    annotator = DeepSeekAnnotator(config["api"], api_key, logger)
    checkpoint_store = CheckpointStore(
        config["output_file"],
        config["failure_file"],
        logger,
        processed_file=config.get("processed_file", ""),
    )
    pipeline = AnnotationPipeline(config, annotator, checkpoint_store, logger)

    try:
        counters = pipeline.run()
    except Exception as exc:
        logger.error("执行失败: %s", exc)
        raise SystemExit(1) from exc

    stats_config = config.get("stats", {})
    stats_enabled = bool(stats_config.get("enabled", True))
    top_n = int(stats_config.get("top_n", 20))
    normalize_with_deepseek = bool(stats_config.get("normalize_with_deepseek", False))
    normalize_batch_size = int(stats_config.get("normalize_batch_size", 30))
    normalize_sleep_seconds = float(stats_config.get("normalize_sleep_seconds", 0.0))
    normalized_output_csv = str(stats_config.get("normalized_output_csv", "")).strip()
    if stats_enabled:
        try:
            log_top_biomarkers(
                config["output_file"],
                logger,
                top_n=top_n,
                enable_deepseek_normalize=normalize_with_deepseek,
                annotation_api_config=config.get("api"),
                api_key=api_key,
                normalize_batch_size=normalize_batch_size,
                normalize_sleep_seconds=normalize_sleep_seconds,
                normalized_output_csv=normalized_output_csv,
            )
        except Exception as exc:
            logger.warning("biomarker频次统计失败: %s", exc)
    else:
        logger.info("已根据配置关闭 biomarker 频次统计。")

    return counters, config
