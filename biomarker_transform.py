import json
from typing import List, Optional, Set, Tuple


def extract_first_json_object(text: str) -> Optional[str]:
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
    return None


def parse_biomarker_response(raw_text: str) -> Tuple[List[dict], Optional[str]]:
    cleaned = raw_text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

    candidates = [cleaned]
    extracted = extract_first_json_object(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(extracted)

    for candidate in candidates:
        try:
            data = json.loads(candidate)
            items = data.get("biomarkers", [])
            if isinstance(items, list):
                return items, None
            return [], "JSON中 biomarkers 字段不是列表"
        except json.JSONDecodeError:
            continue
    return [], "无法解析有效JSON"


def normalize_biomarkers(items: List[dict], allowed_types: Set[str], drop_empty_fields: bool) -> Tuple[List[dict], int]:
    normalized = []
    seen = set()
    filtered = 0

    for item in items:
        if not isinstance(item, dict):
            filtered += 1
            continue

        name = str(item.get("name", "")).strip()
        sentence = str(item.get("sentence", "")).strip()
        raw_type = str(item.get("type", "other")).strip()
        biomarker_type = raw_type if raw_type in allowed_types else "other"

        if drop_empty_fields and (not name or not sentence):
            filtered += 1
            continue

        key = (name, sentence, biomarker_type)
        if key in seen:
            continue
        seen.add(key)

        normalized.append({"name": name, "sentence": sentence, "type": biomarker_type})

    return normalized, filtered
