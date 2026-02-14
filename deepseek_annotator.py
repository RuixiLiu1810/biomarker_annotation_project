import json
import random
import time
from typing import Dict, List

import requests


class DeepSeekAnnotator:
    def __init__(self, api_config: dict, api_key: str, logger):
        self.api_url = api_config["url"]
        self.model = api_config["model"]
        self.timeout_seconds = api_config["timeout_seconds"]
        self.max_retries = api_config["max_retries"]
        self.base_backoff_seconds = api_config["base_backoff_seconds"]
        self.max_backoff_seconds = api_config["max_backoff_seconds"]
        self.temperature = api_config["temperature"]
        self.max_tokens = api_config["max_tokens"]
        self.logger = logger
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    def create_prompt(self, abstract: str) -> str:
        return f"""
请从以下医学文献摘要中识别所有生物标志物（如TNF、IL6、CRP、CEA等）。

要求：
1. 列出所有生物标志物名称
2. 提供包含该标志物的完整句子
3. 判断标志物类型：cytokine, inflammatory, tumor_marker, genetic, protein, metabolic, microRNA, other

返回格式（严格的JSON）：
{{
    "biomarkers": [
        {{
            "name": "标志物名称",
            "type": "标志物类型",
            "sentence": "包含标志物的句子"
        }}
    ]
}}

摘要：
{abstract}
"""

    @staticmethod
    def _extract_first_json_object(text: str) -> str:
        start = text.find("{")
        while start != -1:
            depth = 0
            for index in range(start, len(text)):
                char = text[index]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : index + 1]
            start = text.find("{", start + 1)
        return ""

    @staticmethod
    def _extract_first_json_array(text: str) -> str:
        start = text.find("[")
        while start != -1:
            depth = 0
            for index in range(start, len(text)):
                char = text[index]
                if char == "[":
                    depth += 1
                elif char == "]":
                    depth -= 1
                    if depth == 0:
                        return text[start : index + 1]
            start = text.find("[", start + 1)
        return ""

    @staticmethod
    def _parse_normalize_mapping_data(data) -> Dict[str, str]:
        mapping: Dict[str, str] = {}

        def parse_items(items):
            if not isinstance(items, list):
                return
            for item in items:
                if not isinstance(item, dict):
                    continue
                original = str(
                    item.get("original")
                    or item.get("source")
                    or item.get("name")
                    or item.get("raw")
                    or item.get("原始名")
                    or ""
                ).strip()
                normalized = str(
                    item.get("normalized")
                    or item.get("canonical")
                    or item.get("normalized_name")
                    or item.get("标准化名")
                    or ""
                ).strip()
                if original:
                    mapping[original] = normalized or original

        if isinstance(data, dict):
            if isinstance(data.get("items"), list):
                parse_items(data.get("items"))
            elif isinstance(data.get("mapping"), dict):
                for key, value in data.get("mapping", {}).items():
                    original = str(key).strip()
                    normalized = str(value).strip()
                    if original:
                        mapping[original] = normalized or original
            else:
                # 兼容直接返回 {"IL-6": "IL6", ...}
                for key, value in data.items():
                    if isinstance(value, (str, int, float)):
                        original = str(key).strip()
                        normalized = str(value).strip()
                        if original:
                            mapping[original] = normalized or original
        elif isinstance(data, list):
            parse_items(data)

        return mapping

    def _chat_completion(self, messages: List[dict]) -> Dict[str, object]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        retry_count = 0
        while True:
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                status_code = response.status_code

                if status_code == 429 or status_code >= 500:
                    if retry_count >= self.max_retries:
                        return {
                            "success": False,
                            "content": "",
                            "error_type": "api_retry_exhausted",
                            "status_code": status_code,
                            "retry_count": retry_count,
                            "error_detail": "",
                        }
                    delay = min(self.base_backoff_seconds * (2**retry_count), self.max_backoff_seconds)
                    delay += random.uniform(0, 0.3)
                    retry_count += 1
                    self.logger.warning(
                        "API状态码 %s，重试 %s/%s，等待 %.2f 秒",
                        status_code,
                        retry_count,
                        self.max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                if 400 <= status_code < 500:
                    return {
                        "success": False,
                        "content": response.text[:500],
                        "error_type": "api_client_error",
                        "status_code": status_code,
                        "retry_count": retry_count,
                        "error_detail": "",
                    }

                response.raise_for_status()
                try:
                    payload_data = response.json()
                except ValueError as exc:
                    return {
                        "success": False,
                        "content": response.text[:500],
                        "error_type": "api_invalid_json",
                        "status_code": status_code,
                        "retry_count": retry_count,
                        "error_detail": str(exc),
                    }

                choices = payload_data.get("choices", [])
                if not isinstance(choices, list) or not choices:
                    return {
                        "success": False,
                        "content": str(payload_data)[:500],
                        "error_type": "api_invalid_schema",
                        "status_code": status_code,
                        "retry_count": retry_count,
                        "error_detail": "响应缺少 choices 列表",
                    }
                content = str(choices[0].get("message", {}).get("content", ""))
                return {
                    "success": True,
                    "content": content,
                    "error_type": "",
                    "status_code": status_code,
                    "retry_count": retry_count,
                    "error_detail": "",
                }
            except (requests.Timeout, requests.ConnectionError) as exc:
                if retry_count >= self.max_retries:
                    return {
                        "success": False,
                        "content": "",
                        "error_type": "network_retry_exhausted",
                        "status_code": None,
                        "retry_count": retry_count,
                        "error_detail": str(exc),
                    }
                delay = min(self.base_backoff_seconds * (2**retry_count), self.max_backoff_seconds)
                delay += random.uniform(0, 0.3)
                retry_count += 1
                self.logger.warning(
                    "网络错误，重试 %s/%s，等待 %.2f 秒",
                    retry_count,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
            except requests.RequestException as exc:
                return {
                    "success": False,
                    "content": "",
                    "error_type": "request_exception",
                    "status_code": None,
                    "retry_count": retry_count,
                    "error_detail": str(exc),
                }

    def annotate(self, abstract: str) -> Dict[str, object]:
        return self._chat_completion(
            [
                {"role": "system", "content": "你是一个生物医学专家，专门识别生物标志物。请只返回JSON格式。"},
                {"role": "user", "content": self.create_prompt(abstract)},
            ]
        )

    def normalize_biomarkers(self, names: List[str]) -> Dict[str, object]:
        if not names:
            return {"success": True, "mapping": {}, "error_detail": ""}

        deduped = []
        seen = set()
        for name in names:
            cleaned = str(name).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)

        user_prompt = (
            "请将以下生物标志物名称标准化为统一名称，用于统计与PPI映射。\n"
            "要求：\n"
            "1. 返回严格JSON，不要输出解释。\n"
            "2. 禁止输出 markdown 代码块。\n"
            "3. 输出字段格式：{\"items\":[{\"original\":\"原始名\",\"normalized\":\"标准化名\"}]}。\n"
            "4. 对同义写法统一，例如 IL-6/IL6 -> IL6, TNF-α/TNF-alpha -> TNF, TGF-β1/TGF-beta1 -> TGFB1。\n"
            "5. normalized 优先使用常见基因/蛋白标准缩写（大写、无多余空格）。\n\n"
            "输入列表:\n"
            + "\n".join(f"- {name}" for name in deduped)
        )
        result = self._chat_completion(
            [
                {"role": "system", "content": "你是生物医学命名标准化助手。只返回JSON，不要输出任何多余文本。"},
                {"role": "user", "content": user_prompt},
            ]
        )
        if not result.get("success"):
            return {
                "success": False,
                "mapping": {},
                "error_type": result.get("error_type", "normalize_failed"),
                "error_detail": result.get("error_detail", ""),
            }

        content = str(result.get("content", "")).strip()
        if "```json" in content:
            content = content.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in content:
            content = content.split("```", 1)[1].split("```", 1)[0].strip()

        candidates = [content]
        extracted_object = self._extract_first_json_object(content)
        if extracted_object and extracted_object != content:
            candidates.append(extracted_object)
        extracted_array = self._extract_first_json_array(content)
        if extracted_array and extracted_array != content:
            candidates.append(extracted_array)

        parsed = {}
        for candidate in candidates:
            try:
                data = json.loads(candidate)
                mapping = self._parse_normalize_mapping_data(data)
                if mapping:
                    parsed = mapping
                    break
            except json.JSONDecodeError:
                continue

        if not parsed:
            line_based_mapping: Dict[str, str] = {}
            for line in content.splitlines():
                cleaned = line.strip().lstrip("-*•").strip()
                if not cleaned:
                    continue
                for sep in ["->", "=>", "→", "：", ":", "="]:
                    if sep not in cleaned:
                        continue
                    left, right = cleaned.split(sep, 1)
                    original = left.strip().strip('"').strip("'")
                    normalized = right.strip().strip(",").strip('"').strip("'")
                    if original and normalized:
                        line_based_mapping[original] = normalized
                        break
            if line_based_mapping:
                parsed = line_based_mapping

        if not parsed:
            return {
                "success": False,
                "mapping": {},
                "error_type": "normalize_parse_failed",
                "error_detail": f"无法解析normalize JSON，raw_excerpt={content[:300]}",
            }

        for original in deduped:
            parsed.setdefault(original, original)
        return {"success": True, "mapping": parsed, "error_detail": ""}
