"""Unit tests for Q8 attendance/study-hours discretization and failure-rate pivot table."""

import math
import unittest

import pandas as pd

from src.analyzer import analyze_attendance_study_pivot


class TestAnalyzerQ8(unittest.TestCase):
    """Test suite for Q8 pd.cut discretization, groupby.agg, and pivot_table."""

    def test_clean_dataset_3x3_pivot_with_margins(self) -> None:
        df = pd.read_csv("data/processed/clean_student_analytics.csv")
        result = analyze_attendance_study_pivot(df)

        grouped = result["grouped_summary"]
        pivot = result["failure_rate_pivot"]

        self.assertEqual(len(grouped), 9)
        self.assertEqual(int(grouped["student_count"].sum()), 500)
        self.assertEqual(list(pivot.index), ["Low", "Medium", "High", "All"])
        self.assertEqual(list(pivot.columns), ["Low", "Medium", "High", "All"])
        self.assertAlmostEqual(float(pivot.loc["All", "All"]), 70.80, places=2)

    def test_inclusive_boundary_values_and_empty_groups_are_nan(self) -> None:
        df = pd.DataFrame(
            {
                "Student_ID": ["S1", "S2", "S3", "S4"],
                "Attendance_Rate": [74.9, 75.0, 85.0, 85.1],
                "Study_Hours_per_Week": [19.9, 20.0, 30.0, 30.1],
                "Pass_Fail": ["Fail", "Pass", "Fail", "Pass"],
            }
        )
        result = analyze_attendance_study_pivot(df)
        grouped = result["grouped_summary"]
        pivot = result["failure_rate_pivot"]

        self.assertEqual(int(grouped.loc[("Low", "Low"), "student_count"]), 1)
        self.assertEqual(int(grouped.loc[("Medium", "Medium"), "student_count"]), 2)
        self.assertEqual(int(grouped.loc[("High", "High"), "student_count"]), 1)
        self.assertEqual(int(grouped.loc[("Low", "High"), "student_count"]), 0)

        self.assertTrue(math.isnan(grouped.loc[("Low", "High"), "failure_rate_pct"]))
        self.assertTrue(math.isnan(pivot.loc["Low", "High"]))
        self.assertAlmostEqual(float(pivot.loc["Medium", "Medium"]), 50.0, places=2)
        self.assertAlmostEqual(float(pivot.loc["All", "All"]), 50.0, places=2)

    def test_entirely_missing_category_preserves_4x4_shape_with_nan(self) -> None:
        df = pd.DataFrame(
            {
                "Student_ID": ["S1", "S2"],
                "Attendance_Rate": [60.0, 90.0],
                "Study_Hours_per_Week": [10.0, 35.0],
                "Pass_Fail": ["Fail", "Pass"],
            }
        )
        pivot = analyze_attendance_study_pivot(df)["failure_rate_pivot"]
        self.assertEqual(pivot.shape, (4, 4))
        self.assertTrue(math.isnan(pivot.loc["Medium", "All"]))
        self.assertTrue(math.isnan(pivot.loc["All", "Medium"]))

    def test_missing_columns_and_invalid_cutoffs_raise_value_error(self) -> None:
        df = pd.DataFrame({"Attendance_Rate": [80.0]})
        with self.assertRaises(ValueError):
            analyze_attendance_study_pivot(df)

        valid_df = pd.DataFrame(
            {
                "Attendance_Rate": [80.0],
                "Study_Hours_per_Week": [25.0],
                "Pass_Fail": ["Pass"],
            }
        )
        with self.assertRaises(ValueError):
            analyze_attendance_study_pivot(valid_df, study_low_max=30.0, study_med_max=20.0)


if __name__ == "__main__":
    unittest.main()
