import os
import time
import xml.etree.ElementTree as ET
from typing import Dict, List

import pandas as pd
from Bio import Entrez


def _is_missing_abstract(value) -> bool:
    if pd.isna(value):
        return True
    cleaned = str(value).strip()
    if not cleaned:
        return True
    return cleaned.lower() in {"nan", "none", "null"}


def _extract_abstract_from_article(article) -> str:
    abstract_elements = article.findall(".//AbstractText")
    if not abstract_elements:
        return "[No abstract available]"

    abstract_parts = []
    for elem in abstract_elements:
        text = elem.text or ""
        label = elem.get("Label")
        if label:
            abstract_parts.append(f"{label}: {text}")
        else:
            abstract_parts.append(text)
    result = " ".join(abstract_parts).strip()
    return result if result else "[No abstract available]"


def _fetch_abstracts_by_pmids(
    pmids: List[str],
    batch_size: int,
    sleep_seconds: float,
    max_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
) -> Dict[str, str]:
    pmid_to_abstract = {}
    for start in range(0, len(pmids), batch_size):
        batch = pmids[start : start + batch_size]
        attempt = 0
        while True:
            handle = None
            try:
                handle = Entrez.efetch(db="pubmed", id=batch, retmode="xml")
                xml_data = handle.read()
                root = ET.fromstring(xml_data)

                fetched_pmids = set()
                for article in root.findall(".//PubmedArticle"):
                    pmid_element = article.find(".//PMID")
                    pmid = pmid_element.text.strip() if pmid_element is not None and pmid_element.text else ""
                    if not pmid:
                        continue
                    fetched_pmids.add(pmid)
                    pmid_to_abstract[pmid] = _extract_abstract_from_article(article)

                for pmid in batch:
                    if pmid not in fetched_pmids and pmid not in pmid_to_abstract:
                        pmid_to_abstract[pmid] = "[No abstract available]"
                break
            except Exception as exc:
                if attempt >= max_retries:
                    for pmid in batch:
                        pmid_to_abstract[pmid] = f"[Error: {exc}]"
                    break
                delay = max(0.0, retry_backoff_seconds) * (2 ** attempt)
                attempt += 1
                if delay > 0:
                    time.sleep(delay)
            finally:
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return pmid_to_abstract


def fetch_abstracts_by_query(
    email: str,
    search_term: str,
    max_results: int,
    output_file: str,
    batch_size: int = 100,
    sleep_seconds: float = 0.34,
    request_max_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
) -> Dict[str, object]:
    Entrez.email = email
    handle = Entrez.esearch(db="pubmed", term=search_term, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()
    id_list = record.get("IdList", [])

    abstracts = _fetch_abstracts_by_pmids(
        id_list,
        batch_size=batch_size,
        sleep_seconds=sleep_seconds,
        max_retries=request_max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    rows = [{"PMID": pmid, "Abstract": abstracts.get(pmid, "[No abstract available]")} for pmid in id_list]
    pd.DataFrame(rows).to_csv(output_file, index=False, encoding="utf-8-sig")
    return {"mode": "query", "output_file": output_file, "total_pmids": len(id_list)}


def fill_abstracts_for_pmid_csv(
    email: str,
    input_csv: str,
    output_csv: str,
    pmid_column: str = "PMID",
    abstract_column: str = "Abstract",
    fill_only_missing: bool = True,
    batch_size: int = 100,
    sleep_seconds: float = 0.34,
    request_max_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
) -> Dict[str, object]:
    Entrez.email = email
    df = pd.read_csv(input_csv)
    if pmid_column not in df.columns:
        raise ValueError(f"输入文件缺少列: {pmid_column}")

    if abstract_column not in df.columns:
        df[abstract_column] = ""

    if fill_only_missing:
        mask = df[abstract_column].isna() | (df[abstract_column].astype(str).str.strip() == "")
        target_df = df[mask]
    else:
        target_df = df

    pmids = (
        target_df[pmid_column]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )
    pmids = [pmid for pmid in pmids if pmid]
    unique_pmids = sorted(set(pmids))

    pmid_to_abstract = _fetch_abstracts_by_pmids(
        unique_pmids,
        batch_size=batch_size,
        sleep_seconds=sleep_seconds,
        max_retries=request_max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )

    filled = 0
    for index, row in df.iterrows():
        pmid = str(row.get(pmid_column, "")).strip()
        if not pmid:
            continue
        if fill_only_missing and not _is_missing_abstract(row.get(abstract_column, "")):
            continue
        if pmid in pmid_to_abstract:
            df.at[index, abstract_column] = pmid_to_abstract[pmid]
            filled += 1

    output_dir = os.path.dirname(os.path.abspath(output_csv))
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    return {
        "mode": "pmid_csv",
        "input_csv": input_csv,
        "output_csv": output_csv,
        "unique_pmids": len(unique_pmids),
        "rows_filled": filled,
    }
