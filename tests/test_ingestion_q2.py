"""Unit tests for Q2 duplicate detection, clean CSV export, and audit log."""

import csv
from pathlib import Path
import tempfile
import unittest

from src.ingestion import (
    DEFAULT_RAW_DATA_PATH,
    EXPECTED_COLUMNS,
    export_clean_student_data,
)

HEADER = ",".join(EXPECTED_COLUMNS)


class TestIngestionQ2(unittest.TestCase):
    """Test suite for Q2 curated export, duplicate policy, and audit logging."""

    def _write_csv(self, directory: Path, filename: str, lines: list[str]) -> Path:
        path = directory / filename
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_actual_raw_dataset_exports_500_clean_rows_and_logs_208_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "clean_student_analytics.csv"
            audit_log = Path(tmpdir) / "student_analytics_audit.log"

            summary = export_clean_student_data(
                input_path=DEFAULT_RAW_DATA_PATH,
                output_csv_path=out_csv,
                audit_log_path=audit_log,
            )

            self.assertEqual(summary["total_rows"], 708)
            self.assertEqual(summary["accepted_count"], 500)
            self.assertEqual(summary["rejected_count"], 208)
            self.assertEqual(summary["invalid_count"], 0)
            self.assertEqual(summary["duplicate_count"], 208)

            self.assertTrue(out_csv.exists())
            self.assertTrue(audit_log.exists())

            with open(out_csv, mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 500)
            self.assertEqual(len({r["Student_ID"] for r in rows}), 500)

            log_text = audit_log.read_text(encoding="utf-8")
            self.assertIn("Total input rows   : 708", log_text)
            self.assertIn("Retained clean rows: 500", log_text)
            self.assertIn("Total rejected rows: 208", log_text)
            self.assertEqual(log_text.count("| DUPLICATE |"), 208)

    def test_duplicates_invalid_and_conflicting_records_handled_and_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_csv = self._write_csv(
                Path(tmpdir),
                "mixed.csv",
                [
                    HEADER,
                    "S001,Male,20,85,75,Bachelors,Yes,No,70,Pass",
                    "S001,Male,20,85,75,Bachelors,Yes,No,70,Pass",
                    "S001,Male,25,90,80,Bachelors,Yes,No,75,Pass",
                    "S002,Female,-5,85,75,Masters,Yes,No,70,Pass",
                    "S002,Female,18,85,75,Masters,Yes,No,70,Pass",
                    "S003,Male,20,85,bad,PhD,No,No,65,Fail",
                    "S004,Female,20,85,75",
                ],
            )
            out_csv = Path(tmpdir) / "clean.csv"
            audit_log = Path(tmpdir) / "audit.log"

            summary = export_clean_student_data(
                input_path=raw_csv,
                output_csv_path=out_csv,
                audit_log_path=audit_log,
            )

            self.assertEqual(summary["total_rows"], 7)
            self.assertEqual(summary["accepted_count"], 2)
            self.assertEqual(summary["rejected_count"], 5)
            self.assertEqual(summary["invalid_count"], 3)
            self.assertEqual(summary["duplicate_count"], 2)

            with open(out_csv, mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["Student_ID"] for r in rows], ["S001", "S002"])

            log_text = audit_log.read_text(encoding="utf-8")
            self.assertIn("exact duplicate", log_text)
            self.assertIn("conflicting record", log_text)
            self.assertIn("Study_Hours_per_Week=-5", log_text)
            self.assertIn("could not convert string to float: 'bad'", log_text)
            self.assertIn("Expected 10 columns, found 5", log_text)

    def test_refuses_to_overwrite_raw_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_csv = self._write_csv(
                Path(tmpdir),
                "raw.csv",
                [HEADER, "S001,Male,20,85,75,Bachelors,Yes,No,70,Pass"],
            )
            with self.assertRaises(ValueError):
                export_clean_student_data(
                    input_path=raw_csv,
                    output_csv_path=raw_csv,
                    audit_log_path=Path(tmpdir) / "audit.log",
                )

    def test_missing_input_raises_without_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "clean.csv"
            audit_log = Path(tmpdir) / "audit.log"
            with self.assertRaises(FileNotFoundError):
                export_clean_student_data(
                    input_path=Path(tmpdir) / "missing.csv",
                    output_csv_path=out_csv,
                    audit_log_path=audit_log,
                )
            self.assertFalse(out_csv.exists())
            self.assertFalse(audit_log.exists())


if __name__ == "__main__":
    unittest.main()
