"""Data ingestion, Q1 bounds validation, Q2 curation/audit export, and Q3 early-warning utilities."""

import csv
from datetime import datetime
import logging
import math
from pathlib import Path

import pandas as pd

DEFAULT_RAW_DATA_PATH = Path("data/raw/student_performance_dataset.csv")
DEFAULT_CLEAN_DATA_PATH = Path("data/processed/clean_student_analytics.csv")
DEFAULT_AUDIT_LOG_PATH = Path("data/processed/student_analytics_audit.log")

EXPECTED_COLUMNS = (
    "Student_ID",
    "Gender",
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores",
    "Parental_Education_Level",
    "Internet_Access_at_Home",
    "Extracurricular_Activities",
    "Final_Exam_Score",
    "Pass_Fail",
)

NUMERIC_BOUNDS = {
    "Study_Hours_per_Week": (0.0, 60.0),
    "Attendance_Rate": (0.0, 100.0),
    "Past_Exam_Scores": (0.0, 100.0),
    "Final_Exam_Score": (0.0, 100.0),
}

DUPLICATE_POLICY = (
    "Keep the first valid occurrence for each Student_ID and reject subsequent "
    "exact or conflicting duplicate occurrences."
)

logger = logging.getLogger(__name__)


def validate_record(record: dict[str, str]) -> dict:
    """Validate Student_ID and numeric bounds for a single CSV row."""
    cleaned = {col: value.strip() for col, value in record.items()}
    if not cleaned.get("Student_ID"):
        raise ValueError("Student_ID is missing or empty")

    for col, (low, high) in NUMERIC_BOUNDS.items():
        val = float(cleaned[col])
        if not math.isfinite(val):
            raise ValueError(f"{col} has non-finite value {cleaned[col]!r}")
        if not (low <= val <= high):
            raise ValueError(f"{col}={val:g} is outside [{low:g}, {high:g}]")
        cleaned[col] = int(val) if col != "Attendance_Rate" and val.is_integer() else val

    return cleaned


def read_and_audit_csv(
    input_path: str | Path = DEFAULT_RAW_DATA_PATH,
    deduplicate: bool = False,
) -> dict:
    """Read raw CSV line by line using open(), validate Q1 bounds, and optionally detect duplicates."""
    valid_records = []
    rejected_records = []
    seen_records: dict[str, dict] = {}
    total_rows = 0
    invalid_count = 0
    duplicate_count = 0

    try:
        with open(input_path, mode="r", encoding="utf-8", newline="") as file_handle:
            header_line = file_handle.readline()
            if not header_line.strip():
                raise ValueError(f"Input CSV file is empty: {input_path}")

            header = [
                col.strip().lstrip("\ufeff")
                for col in next(csv.reader([header_line]))
            ]
            missing = [col for col in EXPECTED_COLUMNS if col not in header]
            if missing:
                raise ValueError(f"Missing required column(s): {', '.join(missing)}")

            for line_num, raw_line in enumerate(file_handle, start=2):
                total_rows += 1
                line = raw_line.rstrip("\r\n")
                student_id = None

                try:
                    if not line.strip():
                        raise ValueError("Empty or blank line")
                    fields = next(csv.reader([line]))
                    if len(fields) != len(header):
                        raise ValueError(
                            f"Expected {len(header)} columns, found {len(fields)}"
                        )
                    raw_record = dict(zip(header, fields))
                    student_id = raw_record.get("Student_ID", "").strip() or None
                    validated = validate_record(raw_record)
                except (ValueError, csv.Error) as exc:
                    invalid_count += 1
                    logger.warning("Line %d rejected: %s", line_num, exc)
                    rejected_records.append(
                        {
                            "line_number": line_num,
                            "student_id": student_id,
                            "category": "INVALID",
                            "reason": str(exc),
                            "raw_line": line,
                        }
                    )
                    continue

                if deduplicate:
                    sid = validated["Student_ID"]
                    if sid in seen_records:
                        dup_type = (
                            "exact duplicate"
                            if validated == seen_records[sid]
                            else "conflicting record"
                        )
                        reason = f"Duplicate Student_ID ({dup_type}; retained first occurrence)"
                        duplicate_count += 1
                        logger.warning("Line %d rejected (%s): %s", line_num, sid, reason)
                        rejected_records.append(
                            {
                                "line_number": line_num,
                                "student_id": sid,
                                "category": "DUPLICATE",
                                "reason": reason,
                                "raw_line": line,
                            }
                        )
                        continue
                    seen_records[sid] = validated

                valid_records.append(validated)
    except FileNotFoundError:
        logger.error("Input CSV file not found: %s", input_path)
        raise

    logger.info(
        "Audit complete for %s | total=%d | accepted=%d | rejected=%d (invalid=%d, duplicate=%d)",
        input_path,
        total_rows,
        len(valid_records),
        len(rejected_records),
        invalid_count,
        duplicate_count,
    )
    return {
        "total_rows": total_rows,
        "accepted_count": len(valid_records),
        "rejected_count": len(rejected_records),
        "invalid_count": invalid_count,
        "duplicate_count": duplicate_count,
        "valid_records": valid_records,
        "rejected_records": rejected_records,
    }


def export_clean_student_data(
    input_path: str | Path = DEFAULT_RAW_DATA_PATH,
    output_csv_path: str | Path = DEFAULT_CLEAN_DATA_PATH,
    audit_log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
) -> dict:
    """Run Q1+Q2 validation and deduplication, then write clean CSV and audit log."""
    in_path = Path(input_path)
    out_csv = Path(output_csv_path)
    audit_log = Path(audit_log_path)

    if out_csv.resolve() == in_path.resolve():
        raise ValueError("Output CSV path must not overwrite the raw input CSV.")

    summary = read_and_audit_csv(input_path=in_path, deduplicate=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, mode="w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EXPECTED_COLUMNS)
        writer.writeheader()
        writer.writerows(summary["valid_records"])

    audit_log.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_log, mode="w", encoding="utf-8") as log_file:
        log_file.write("Student Analytics Ingestion Audit Report\n")
        log_file.write("=" * 45 + "\n")
        log_file.write(f"Generated at       : {datetime.now().isoformat(timespec='seconds')}\n")
        log_file.write(f"Input file         : {in_path}\n")
        log_file.write(f"Clean output CSV   : {out_csv}\n")
        log_file.write(f"Duplicate policy   : {DUPLICATE_POLICY}\n\n")
        log_file.write("Summary Counts\n")
        log_file.write("-" * 45 + "\n")
        log_file.write(f"Total input rows   : {summary['total_rows']}\n")
        log_file.write(f"Retained clean rows: {summary['accepted_count']}\n")
        log_file.write(f"Total rejected rows: {summary['rejected_count']}\n")
        log_file.write(f"  - Invalid/corrupt: {summary['invalid_count']}\n")
        log_file.write(f"  - Duplicate IDs  : {summary['duplicate_count']}\n\n")
        log_file.write("Rejected Records\n")
        log_file.write("-" * 45 + "\n")
        if not summary["rejected_records"]:
            log_file.write("None\n")
        else:
            for item in summary["rejected_records"]:
                sid = item["student_id"] or "<unknown>"
                log_file.write(
                    f"Line {item['line_number']} | {item['category']} | "
                    f"Student_ID={sid} | {item['reason']} | raw={item['raw_line']}\n"
                )

    logger.info("Exported clean CSV to %s and audit log to %s", out_csv, audit_log)
    summary["output_csv_path"] = str(out_csv)
    summary["audit_log_path"] = str(audit_log)
    return summary


class AcademicEarlyWarningSystem:
    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.data = None

    def load_from_csv(self):
        self.data = pd.read_csv(self.csv_file)

        required_columns = ["Student_ID", "Final_Exam_Score"]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(f"Missing column: {column}")

        return self.data

    def predict_student_at_risk(self, pass_mark=50.0):
        if pass_mark < 0:
            raise ValueError("pasmark cannot be negative\n")
        if self.data is None:
            raise RuntimeError("Load the CSV FILE")
        at_risk = self.data[self.data["Final_Exam_Score"] < pass_mark]
        return at_risk

    def summary_report(self):
        if self.data is None:
            raise RuntimeError("Load the CSV first")

        total_students = len(self.data)
        students_at_risk = self.predict_student_at_risk()

        at_risk_count = len(students_at_risk)
        passed_count = total_students - at_risk_count

        pass_percentage = (
            (passed_count / total_students) * 100 if total_students > 0 else 0
        )

        report = {
            "Total_Students": total_students,
            "Students_at_risk": students_at_risk,
            "Passed Students": passed_count,
            "pass_percentage": round(pass_percentage, 2),
        }
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        summary = export_clean_student_data()
        print(
            f"Audited {summary['total_rows']} rows: "
            f"{summary['accepted_count']} retained, "
            f"{summary['rejected_count']} rejected "
            f"({summary['invalid_count']} invalid, {summary['duplicate_count']} duplicates)."
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"Audit aborted: {err}")
