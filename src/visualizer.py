import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
import plotly.express as px


# matplotlib
def plot_actual_vs_predicted(actual_scores, predicted_scores):
    """
    Plot actual versus predicted final exam scores.
    """

    fig, ax = plt.subplots()
    ax.scatter(actual_scores, predicted_scores,
               color='blue',
               alpha=0.7,
               label='Student Scores')
    ax.set_xlabel("Actual Final Exam Scores")
    ax.set_ylabel("Predicted Final Exam Scores")
    ax.plot([0, 100], [0, 100], color='red', linestyle='--', label='Ideal Prediction')
    ax.axhline(y=50, color='orange', linestyle=':', label='Failure Boundary Threshold(y=50)')
    ax.set_title("Actual vs Predicted Final Exam Scores")
    ax.legend()
    fig.savefig("reports/figures/actual_vs_predicted_scores.png", dpi=300, bbox_inches='tight')
    plt.show()


# seaborn-heatmap
def plot_correlation_heatmap(df):
    """
    Plot a correlation heatmap of academic performance metrics.
    """

    numeric_columns = [
        "Study_Hours_per_Week",
        "Attendance_Rate",
        "Past_Exam_Scores",
        "Final_Exam_Score"
    ]
    correlation_matrix = df[numeric_columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap of Academic Performance")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.show()


def add_performance_tier(df):
    result = df.copy()

    result["performance_tier"] = pd.cut(
        result["Final_Exam_Score"],
        bins=[-float("inf"), 50, 70, float("inf")],
        labels=["At-Risk", "Pass", "Distinction"],
        right=False
    )

    return result


#seaborn-jointplot
def plot_attendance_vs_study_hours(df):
    """
    Plot the relationship between attendance and study hours.
    """
    df = add_performance_tier(df)

    joint = sns.jointplot(
        data=df,
        x = "Study_Hours_per_Week",
        y= "Attendance_Rate",
        hue = "performance_tier",
        kind = "scatter",
        height = 7
    )
    sns.despine()
    joint.savefig("reports/figures/attendance_vs_study_hours.png", dpi=300, bbox_inches='tight')
    plt.show()


# plotly-dashbord
def create_dashboard(df):
    """
    Create an interactive academic performance dashboard.
    """
    df = add_performance_tier(df)

    #risk filter
    fig = px.scatter(
        df,
        x = "Study_Hours_per_Week",
        y = "Final_Exam_Score",
        #color = "Pass_Fail",
        color = "performance_tier",
        symbol = "Gender",
        hover_data = ["Student_ID", "Attendance_Rate", "Past_Exam_Scores"],
        title = "Academic Performance Dashboard",
        labels = {
            "Study_Hours_per_Week": "Study Hours per Week",
            "Final_Exam_Score": "Final Exam Score",
        }
    )

    # cohort filter
    fig.update_layout(
        updatemenus = [
            dict(
                buttons = [
                    dict(label ="All", method = "update", args = [{"visible":[True] * len(fig.data)}]),
                    dict(label ="Male", method = "update", args = [{"visible":["Male" in trace.name for trace in fig.data]}]),
                    dict(label ="Female", method = "update", args = [{"visible":["Female" in trace.name for trace in fig.data]}])
                ],
                direction="down",
                showactive=True,
                x=0.98,
                y=1.12,
                xanchor="right",
                yanchor="top"
            )
        ]
    )

    # slider
    fig.add_hline(
        y = 50,
        line_dash = "dash",
        line_color = "red",
        annotation_text = "Grade Cutoff"
    )

    slider_steps = []

    for score in range(0, 101, 5):
        slider_steps.append(
            dict(
                method="relayout",
                label=str(score),
                args=[{
                    "shapes[0].y0": score,
                    "shapes[0].y1": score
                }]
            )
        )

    fig.update_layout(
        sliders=[
            dict(
                active=10,
                currentvalue={"prefix": "Grade Cutoff: "},
                steps=slider_steps
            )
        ]
    )

    fig.write_html("reports/interactive_dashboard.html")

    fig.show()
