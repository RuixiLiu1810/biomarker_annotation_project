import json
import os


def _default_processed_output_path(output_file: str) -> str:
    base, ext = os.path.splitext(output_file)
    if ext.lower() == ".csv":
        return f"{base}.processed.csv"
    return f"{output_file}.processed.csv"


def _apply_stats_defaults(config: dict) -> None:
    stats = config.get("stats")
    if stats is None:
        config["stats"] = {
            "enabled": True,
            "top_n": 20,
            "skip_annotation_if_output_exists": True,
            "normalize_with_deepseek": False,
            "normalize_batch_size": 30,
            "normalize_sleep_seconds": 0.0,
            "normalized_output_csv": "",
        }
        return

    if not isinstance(stats, dict):
        raise ValueError("stats 配置必须是对象")

    stats.setdefault("enabled", True)
    stats.setdefault("top_n", 20)
    stats.setdefault("skip_annotation_if_output_exists", True)
    stats.setdefault("normalize_with_deepseek", False)
    stats.setdefault("normalize_batch_size", 30)
    stats.setdefault("normalize_sleep_seconds", 0.0)
    stats.setdefault("normalized_output_csv", "")


def _apply_run_defaults(config: dict) -> None:
    run = config.get("run")
    if not isinstance(run, dict):
        return
    run.setdefault("retry_failed_on_resume", False)


def _extract_annotation_config(raw_config: dict) -> dict:
    annotation_section = raw_config.get("annotation")
    if annotation_section is None:
        return dict(raw_config)
    if not isinstance(annotation_section, dict):
        raise ValueError("annotation 配置必须是对象")
    return dict(annotation_section)


def load_config(path: str) -> dict:
    config_path = os.path.abspath(path)
    config_dir = os.path.dirname(config_path)
    with open(config_path, "r", encoding="utf-8") as config_file:
        raw_config = json.load(config_file)

    config = _extract_annotation_config(raw_config)
    _apply_stats_defaults(config)
    _apply_run_defaults(config)

    config["_config_path"] = config_path
    config["_config_dir"] = config_dir
    for key in ["input_file", "output_file", "failure_file"]:
        if key in config and not os.path.isabs(config[key]):
            config[key] = os.path.abspath(os.path.join(config_dir, config[key]))

    processed_file = str(config.get("processed_file", "")).strip()
    if processed_file:
        if not os.path.isabs(processed_file):
            config["processed_file"] = os.path.abspath(os.path.join(config_dir, processed_file))
    else:
        if "output_file" in config:
            config["processed_file"] = _default_processed_output_path(config["output_file"])
        else:
            config["processed_file"] = ""

    normalized_output = str(config.get("stats", {}).get("normalized_output_csv", "")).strip()
    if normalized_output and not os.path.isabs(normalized_output):
        config["stats"]["normalized_output_csv"] = os.path.abspath(os.path.join(config_dir, normalized_output))
    return config


def validate_config(config: dict) -> None:
    required_top_level = ["input_file", "output_file", "failure_file", "abstract_column", "api", "run", "validation"]
    for key in required_top_level:
        if key not in config:
            raise ValueError(f"配置缺少字段: {key}")

    required_api = [
        "url",
        "model",
        "api_key_env",
        "api_key",
        "timeout_seconds",
        "max_retries",
        "base_backoff_seconds",
        "max_backoff_seconds",
        "temperature",
        "max_tokens",
    ]
    for key in required_api:
        if key not in config["api"]:
            raise ValueError(f"配置缺少 api.{key}")

    required_run = ["sleep_seconds", "save_every", "resume"]
    for key in required_run:
        if key not in config["run"]:
            raise ValueError(f"配置缺少 run.{key}")

    required_validation = ["allowed_types", "drop_if_sentence_not_in_abstract", "drop_empty_fields"]
    for key in required_validation:
        if key not in config["validation"]:
            raise ValueError(f"配置缺少 validation.{key}")

    if config["run"]["save_every"] <= 0:
        raise ValueError("run.save_every 必须大于 0")
    if config["api"]["max_retries"] < 0:
        raise ValueError("api.max_retries 必须大于等于 0")
    if int(config["stats"]["top_n"]) <= 0:
        raise ValueError("stats.top_n 必须大于 0")
    if int(config["stats"]["normalize_batch_size"]) <= 0:
        raise ValueError("stats.normalize_batch_size 必须大于 0")
    if float(config["stats"]["normalize_sleep_seconds"]) < 0:
        raise ValueError("stats.normalize_sleep_seconds 必须大于等于 0")
    if not os.path.exists(config["input_file"]):
        raise ValueError(f"输入文件不存在: {config['input_file']}")


def resolve_api_key(config: dict) -> str:
    env_name = config["api"]["api_key_env"]
    env_value = os.getenv(env_name, "").strip()
    if env_value:
        return env_value

    fallback = str(config["api"].get("api_key", "")).strip()
    if fallback:
        return fallback

    raise ValueError(f"未找到 API Key。请设置环境变量 {env_name} 或在 config.api.api_key 中填写。")
