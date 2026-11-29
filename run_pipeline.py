
from pathlib import Path
import logging
import sys

import pandas as pd

# Import the required functions from the project modules
from src.ingestion import export_clean_student_data
from src.analyzer import (
    create_study_habit_features,
    analyze_at_risk_students,
    perform_multiple_linear_regression,
    compare_standardized_influence,
    analyze_attendance_study_pivot
)
from src.visualizer import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_attendance_vs_study_hours,
    create_dashboard
)


# Define project directories and configuration
BASE_DIR = Path(__file__).resolve().parent

RAW_DATA = BASE_DIR / "data/raw/student_performance_dataset.csv"
CLEAN_DATA = BASE_DIR / "data/processed/clean_student_analytics.csv"

REPORTS_DIR = BASE_DIR / "reports"
PASS_MARK = 60.0

sys.path.insert(0, str(BASE_DIR))

# Configure logging to track pipeline execution
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# Load and clean the raw student dataset
def load_data():

    logger.info("Starting data ingestion...")

    summary = export_clean_student_data(
        input_path=RAW_DATA,
        output_csv_path=CLEAN_DATA
    )

    logger.info("Total records: %d", summary["total_rows"])
    logger.info("Accepted records: %d", summary["accepted_count"])
    logger.info("Rejected records: %d", summary["rejected_count"])

    return pd.read_csv(CLEAN_DATA)


# Generate additional features from the cleaned dataset
def process_features(data):

    logger.info("Performing feature engineering...")

    data = create_study_habit_features(data)

    output_path = BASE_DIR / "data/processed/student_features.csv"
    data.to_csv(output_path, index=False)

    return data


# Perform risk analysis, regression and statistical analysis
def run_analysis(data):

    logger.info("Analyzing student performance...")

    # Identify students who are at risk of academic failure
    risk_results = analyze_at_risk_students(
        data,
        pass_mark=PASS_MARK
    )

    print("\nAt-Risk Student Analysis")
    for key, value in risk_results.items():
        if not isinstance(value, set):
            print(f"{key}: {value}")

    # Predict academic performance using multiple linear regression
    regression_results = perform_multiple_linear_regression(data)

    print("\nRegression Results")
    for key, value in regression_results.items():
        if key not in ("Actual Scores", "Predicted Scores"):
            print(f"{key}: {value}")

    # Measure the relative influence of different features
    influence_results = compare_standardized_influence(data)

    print("\nStandardized Feature Influence")
    for feature, value in influence_results.items():
        print(f"{feature}: {value:.4f}")

    # Analyze the relationship between attendance and study hours
    pivot_results = analyze_attendance_study_pivot(data)

    print("\nFailure Rate Analysis")
    print(pivot_results["failure_rate_pivot"])

    # Export analysis results for future reference
    risk_summary = {
        key: value
        for key, value in risk_results.items()
        if not isinstance(value, set)
    }

    pd.DataFrame([risk_summary]).to_csv(
        REPORTS_DIR / "risk_analysis_summary.csv",
        index=False
    )

    regression_summary = {
        key: value
        for key, value in regression_results.items()
        if key not in ("Actual Scores", "Predicted Scores")
    }

    pd.DataFrame([regression_summary]).to_csv(
        REPORTS_DIR / "regression_results.csv",
        index=False
    )

    pd.DataFrame([influence_results]).to_csv(
        REPORTS_DIR / "feature_influence.csv",
        index=False
    )

    pivot_results["failure_rate_pivot"].to_csv(
        REPORTS_DIR / "failure_rate_pivot.csv"
    )

    return regression_results


# Generate graphical representations of the analysis
def generate_visualizations(data, regression_results):

    logger.info("Generating visualizations...")

    plot_actual_vs_predicted(
        regression_results["Actual Scores"],
        regression_results["Predicted Scores"]
    )

    plot_correlation_heatmap(data)

    plot_attendance_vs_study_hours(data)


# Generate the interactive academic performance dashboard
def generate_dashboard(data):

    logger.info("Creating interactive dashboard...")

    create_dashboard(data)


# Main function that controls the execution order of the pipeline
def main():

    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        (BASE_DIR / "data/processed").mkdir(
            parents=True,
            exist_ok=True
        )

        # Step 1: Data ingestion and cleaning
        data = load_data()

        # Step 2: Feature engineering
        data = process_features(data)

        # Step 3: Academic performance analysis
        regression_results = run_analysis(data)

        # Step 4: Generate visualizations
        generate_visualizations(data, regression_results)

        # Step 5: Generate interactive dashboard
        generate_dashboard(data)

        logger.info("Project execution completed successfully.")

    except Exception:
        logger.exception("Project execution failed.")
        raise


# Start the pipeline when this file is executed directly
if __name__ == "__main__":
    main()
