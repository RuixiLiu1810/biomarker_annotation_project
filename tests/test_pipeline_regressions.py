import logging
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import pandas as pd

if "Bio" not in sys.modules:
    bio_module = types.ModuleType("Bio")
    bio_module.Entrez = types.SimpleNamespace(email="")
    sys.modules["Bio"] = bio_module

from annotation_pipeline import AnnotationPipeline, _build_input_signature, _sentence_matches_abstract
from biomarker_stats import count_biomarkers_by_document
from biomarker_transform import normalize_biomarkers
from checkpoint_store import CheckpointStore
from pubmed_fetcher import fill_abstracts_for_pmid_csv
from run_pipeline import _existing_output_matches_current_input


class _FakeAnnotatorNoResult:
    def __init__(self):
        self.calls = 0

    def annotate(self, _abstract: str):
        self.calls += 1
        return {
            "success": True,
            "content": '{"biomarkers": []}',
            "status_code": 200,
            "retry_count": 0,
            "error_detail": "",
        }


class PipelineRegressionTests(unittest.TestCase):
    def test_fill_abstracts_treats_nan_as_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_csv = os.path.join(tmp_dir, "input.csv")
            output_csv = os.path.join(tmp_dir, "output.csv")
            pd.DataFrame(
                [
                    {"PMID": "1", "Abstract": None},
                    {"PMID": "2", "Abstract": ""},
                    {"PMID": "3", "Abstract": "already"},
                ]
            ).to_csv(input_csv, index=False)

            with mock.patch(
                "pubmed_fetcher._fetch_abstracts_by_pmids",
                return_value={"1": "A1", "2": "A2", "3": "A3"},
            ) as mocked_fetch:
                result = fill_abstracts_for_pmid_csv(
                    email="test@example.com",
                    input_csv=input_csv,
                    output_csv=output_csv,
                    fill_only_missing=True,
                )
                mocked_fetch.assert_called_once()

            output_df = pd.read_csv(output_csv)
            self.assertEqual(output_df.loc[0, "Abstract"], "A1")
            self.assertEqual(output_df.loc[1, "Abstract"], "A2")
            self.assertEqual(output_df.loc[2, "Abstract"], "already")
            self.assertEqual(result["rows_filled"], 2)

    def test_count_biomarkers_grouped_by_signature_and_row_id(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            training_csv = os.path.join(tmp_dir, "training.csv")
            pd.DataFrame(
                [
                    {"source_row_id": 0, "input_signature": "sig_a", "biomarker": "IL6"},
                    {"source_row_id": 0, "input_signature": "sig_b", "biomarker": "IL6"},
                    {"source_row_id": 0, "input_signature": "sig_b", "biomarker": "TNF"},
                ]
            ).to_csv(training_csv, index=False)

            counts = dict(count_biomarkers_by_document(training_csv))
            self.assertEqual(counts.get("IL6"), 2)
            self.assertEqual(counts.get("TNF"), 1)

    def test_resume_skips_rows_without_extracted_biomarkers(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_csv = os.path.join(tmp_dir, "input.csv")
            output_csv = os.path.join(tmp_dir, "output.csv")
            failure_csv = os.path.join(tmp_dir, "failure.csv")
            processed_csv = os.path.join(tmp_dir, "processed.csv")
            pd.DataFrame([{"Abstract": "No biomarker here."}]).to_csv(input_csv, index=False)

            logger = logging.getLogger("pipeline-regression-test")
            logger.disabled = True
            checkpoint_store = CheckpointStore(
                output_file=output_csv,
                failure_file=failure_csv,
                logger=logger,
                processed_file=processed_csv,
            )
            config = {
                "input_file": input_csv,
                "abstract_column": "Abstract",
                "run": {
                    "resume": True,
                    "retry_failed_on_resume": False,
                    "save_every": 1,
                    "sleep_seconds": 0.0,
                },
                "validation": {
                    "allowed_types": ["other"],
                    "drop_if_sentence_not_in_abstract": True,
                    "drop_empty_fields": True,
                },
            }

            first_annotator = _FakeAnnotatorNoResult()
            first_run = AnnotationPipeline(config, first_annotator, checkpoint_store, logger).run()
            self.assertEqual(first_run["processed_inputs"], 1)
            self.assertEqual(first_run["success_inputs"], 0)
            self.assertEqual(first_annotator.calls, 1)

            second_annotator = _FakeAnnotatorNoResult()
            second_run = AnnotationPipeline(config, second_annotator, checkpoint_store, logger).run()
            self.assertEqual(second_annotator.calls, 0)
            self.assertEqual(second_run["skipped_resume"], 1)
            self.assertEqual(second_run["processed_inputs"], 0)

            processed_df = pd.read_csv(processed_csv)
            self.assertIn("no_valid_biomarker", set(processed_df["status"].astype(str)))

    def test_existing_output_match_uses_input_signature(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_csv = os.path.join(tmp_dir, "input.csv")
            output_csv = os.path.join(tmp_dir, "output.csv")
            failure_csv = os.path.join(tmp_dir, "failure.csv")
            processed_csv = os.path.join(tmp_dir, "processed.csv")

            pd.DataFrame([{"Abstract": "text"}]).to_csv(input_csv, index=False)
            pd.DataFrame([{"source_row_id": 0, "biomarker": "IL6"}]).to_csv(output_csv, index=False)

            annotation_config = {
                "input_file": input_csv,
                "output_file": output_csv,
                "failure_file": failure_csv,
                "processed_file": processed_csv,
                "abstract_column": "Abstract",
            }
            signature = _build_input_signature(input_csv, "Abstract")

            pd.DataFrame(
                [{"source_row_id": 0, "status": "success", "input_signature": "old_signature"}]
            ).to_csv(processed_csv, index=False)
            self.assertFalse(_existing_output_matches_current_input(annotation_config))

            pd.DataFrame(
                [{"source_row_id": 0, "status": "success", "input_signature": signature}]
            ).to_csv(processed_csv, index=False)
            self.assertTrue(_existing_output_matches_current_input(annotation_config))

    def test_type_normalization_is_case_insensitive(self):
        items = [
            {"name": "IL6", "sentence": "IL6 increased", "type": "Cytokine"},
            {"name": "miR-21", "sentence": "miR-21 changed", "type": "miRNA"},
        ]
        normalized, filtered = normalize_biomarkers(items, {"cytokine", "microRNA", "other"}, drop_empty_fields=True)
        self.assertEqual(filtered, 0)
        self.assertEqual(normalized[0]["type"], "cytokine")
        self.assertEqual(normalized[1]["type"], "microRNA")

    def test_sentence_match_tolerates_minor_format_differences(self):
        sentence = "IL-6 levels increased."
        abstract = "In patients, IL6 levels increased significantly"
        self.assertTrue(_sentence_matches_abstract(sentence, abstract))


if __name__ == "__main__":
    unittest.main()
