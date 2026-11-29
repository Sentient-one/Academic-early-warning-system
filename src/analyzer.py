import numpy as np
import pandas as pd

def create_study_habit_features(data):
    #extracting numpy array
    study =data["Study_Hours_per_Week"].to_numpy(dtype=float)
    attendance=data["Attendance_Rate"].to_numpy(dtype=float)

    #calculating interaction using np.multiply
    product=np.multiply(study,attendance)

    #min max function
    def min_max_scale(x):
        minimum =np.min(x)
        maximum= np.max(x)

        if maximum ==minimum:
            return np.zeros_like(x)
        return (x-minimum) / (maximum - minimum)

     # Scale the features
    study_scaled = min_max_scale(study)
    attendance_scaled = min_max_scale(attendance)
    product_scaled = min_max_scale(product)

    # Verifying calculations using allclose()
    assert np.allclose(product, np.multiply(study, attendance))
    assert np.allclose(study_scaled, min_max_scale(study))
    assert np.allclose(attendance_scaled, min_max_scale(attendance))
    assert np.allclose(product_scaled, min_max_scale(product))

    # Adding features to DataFrame
    result = data.copy()
    result["Study_Attendance_Product"] = product
    result["Study_Hours_Scaled"] = study_scaled
    result["Attendance_Scaled"] = attendance_scaled
    result["Product_Scaled"] = product_scaled

    print("Q4 completed successfully!")
    return result




def analyze_at_risk_students(data,pass_mark=60.0):

    if pass_mark < 0:
        raise ValueError("pass mark should not be negative")

    required_columns=["Student_ID","Study_Hours_per_Week","Attendance_Rate","Final_Exam_Score"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"The required column {column} is missing")



    scores=data["Final_Exam_Score"].to_numpy(dtype=float)
    study_hours=data["Study_Hours_per_Week"].to_numpy(dtype=float)
    attendance=data["Attendance_Rate"].to_numpy(dtype=float)
    student_ids=data["Student_ID"].to_numpy()

    #identifying students at risk and the students who are not at risk

    at_risk_mask= scores<pass_mark
    passing_mark= scores>=pass_mark

    at_risk_students=data[at_risk_mask]
    passing_students=data[passing_mark]


    #overall statistics

    total_students=len(scores)
    at_risk_count=np.sum(at_risk_mask)
    passing_count= np .sum(passing_mark)

    failure_rate=(at_risk_count / total_students) * 100 if total_students else 0

    #calculating the mean and standard deviation
    mean_study_hours=np.mean(study_hours) if total_students else 0
    std_study_hours=np.std(study_hours) if total_students else 0

    mean_attendance=np.mean(attendance) if total_students else 0
    std_attendance= np.std(attendance) if total_students else 0

    #finding the thresholds with failures above 50%

    def find_threshold(feature):
        #it requires a reasonably sized group

        min_group_size= max(5,int(np.ceil(0.05 * total_students)))

        for threshold in np.sort(np.unique(feature)):
            mask=feature <= threshold
            group_size =np.sum(mask)
            if group_size < min_group_size:
                continue
            group_failure_rate=np.mean(at_risk_mask[mask])

            if group_failure_rate >0.50:
                return{
					"threshold":float(threshold),
                    "failure_rate":float(group_failure_rate *100),
                    "students_in_group": int(group_size)
				}
        return None
    study_threshold= find_threshold(study_hours)
    attendance_threshold=find_threshold(attendance)

    #identify students with low attendence threshold or low study hours threshold

    low_study_mask=(study_hours <= study_threshold["threshold"] if study_threshold is not None else
                    np.zeros(total_students,dtype=bool))

    low_attendance_mask=(
		attendance <=attendance_threshold["threshold"] if attendance_threshold is not None
        else np.zeros(total_students,dtype=bool)
	)

    combined_risk_mask=low_study_mask | low_attendance_mask
    combined_high_risk_mask= low_study_mask & low_attendance_mask


    #using sets to compare student values
    at_risk_ids=set(student_ids[at_risk_mask])
    combined_risk_ids=set(student_ids[combined_risk_mask])

    #summarizing
    results = {
        "Total Students": int(total_students),
        "At-Risk Students": int(at_risk_count),
        "Passing Students": int(passing_count),
        "Failure Rate (%)": round(float(failure_rate), 2),

        "Mean Study Hours": round(float(mean_study_hours), 2),
        "Study Hours Standard Deviation": round(float(std_study_hours), 2),

        "Mean Attendance": round(float(mean_attendance), 2),
        "Attendance Standard Deviation": round(float(std_attendance), 2),

        "Study Hour Threshold": study_threshold,
        "Attendance Threshold": attendance_threshold,

        "Students with Either Risk Condition": int(np.sum(combined_risk_mask)),
        "Students with Both Risk Conditions": int(np.sum(combined_high_risk_mask)),

        "At-Risk Student IDs": at_risk_ids,
        "Combined Risk Student IDs": combined_risk_ids
    }

    return results



'''Q4'''

#implementing the regression model
def perform_multiple_linear_regression(data):

    #extracting independent variables
    study_hours= data["Study_Hours_per_Week"].to_numpy(dtype=float)
    attendance= data["Attendance_Rate"].to_numpy(dtype=float)
    previous_score =data["Past_Exam_Scores"].to_numpy(dtype=float)

    #extracting dependent variable

    final_score=data["Final_Exam_Score"].to_numpy(dtype=float)

    X=np.column_stack((
		np.ones(len(data)),study_hours,
        attendance, previous_score
	))

    #calculating the regression coefficients
    coefficients= np.linalg.lstsq(X,final_score, rcond= None)[0]
    #predict final exam Scores

    predicted_scores =X @ coefficients
    #calculate R-squared
    ss_total= np.sum((final_score - np .mean(final_score))**2)
    ss_residual= np.sum((final_score - predicted_scores)**2)

    r_squared=1-(ss_residual /ss_total)

    results={
       "Intercept": coefficients[0],
        "Study Hours Coefficient": coefficients[1],
        "Attendance Coefficient": coefficients[2],
        "Previous Score Coefficient": coefficients[3],
        "R-squared": r_squared,
        "Actual Scores": final_score,
        "Predicted Scores": predicted_scores

	}

    return results

'''
RESULTS OBTAINED

Regression Results:
Intercept : 17.478006686512234
Study Hours Coefficient : 0.28444279829685104
Attendance Coefficient : 0.20757788353530063
Previous Score Coefficient : 0.2126593632661132
R-squared : 0.5838088789885307
'''



#comparing attendance and study hour influence

def compare_standardized_influence(data):
    study=data["Study_Hours_per_Week"].to_numpy(dtype=float)
    attendance=data["Attendance_Rate"].to_numpy(dtype=float)
    previous =data["Past_Exam_Scores"].to_numpy(dtype=float)
    final=data["Final_Exam_Score"].to_numpy(dtype=float)

    #standardizing the variable required

    study_z=(study-np.mean(study)) / np.std(study)
    attendance_z=(attendance - np.mean(attendance)) /np.std(attendance)
    previous_z = (previous - np.mean(previous)) /np.std(previous)
    final_z=(final - np.mean(final)) /np.std(final)


    #comapring the standardized feature matrix

    X=np.column_stack((
		np.ones(len(data)),
        study_z,
        attendance_z,
        previous_z
	))

    #calculating the standardized coefficients

    coefficients =np.linalg.lstsq(X,final_z,rcond=None)[0]
    results={
		"Study Hours Influence":coefficients[1],
        "Attendance Influence" : coefficients[2],
        "Previous Score Influence": coefficients[3]
	}

    return results










TIER_LABELS = ("Low", "Medium", "High")
ALL_LABELS = ("Low", "Medium", "High", "All")


def analyze_attendance_study_pivot(
    data: pd.DataFrame,
    study_low_max: float = 20.0,
    study_med_max: float = 30.0,
    pass_mark: float | None = None,
) -> dict:
    """Discretize attendance and study hours (Q8) and compute 3x3 failure-rate pivot table.

    Attendance categories: Low (< 75%), Medium (75% through 85%), High (> 85%).
    Study-hour cutoffs (default 20 and 30 hrs/week, near dataset tertiles):
    Low (< 20), Medium (20 through 30), High (> 30).
    Failure defaults to Pass_Fail == "Fail" (equivalent to Final_Exam_Score < 60 in this dataset).
    """
    if study_low_max <= 0 or study_med_max <= study_low_max:
        raise ValueError("Require 0 < study_low_max < study_med_max.")

    required = ["Attendance_Rate", "Study_Hours_per_Week"]
    required.append("Final_Exam_Score" if pass_mark is not None else "Pass_Fail")
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    df = data.copy()
    if pass_mark is not None:
        if pass_mark < 0:
            raise ValueError("pass_mark cannot be negative.")
        df["is_fail"] = (df["Final_Exam_Score"].astype(float) < pass_mark).astype(float)
        failure_rule = f"Final_Exam_Score < {pass_mark:g}"
    else:
        labels = df["Pass_Fail"].astype(str).str.strip()
        if not labels.isin(["Pass", "Fail"]).all():
            raise ValueError("Pass_Fail must contain only 'Pass' and 'Fail'.")
        df["is_fail"] = (labels == "Fail").astype(float)
        failure_rule = "Pass_Fail == 'Fail'"

    att_bins = [-np.inf, np.nextafter(75.0, -np.inf), 85.0, np.inf]
    study_bins = [-np.inf, np.nextafter(study_low_max, -np.inf), study_med_max, np.inf]

    df["Attendance_Category"] = pd.cut(
        df["Attendance_Rate"].astype(float), bins=att_bins, labels=TIER_LABELS
    )
    df["Study_Hours_Category"] = pd.cut(
        df["Study_Hours_per_Week"].astype(float), bins=study_bins, labels=TIER_LABELS
    )

    grouped = (
        df.groupby(["Attendance_Category", "Study_Hours_Category"], observed=False)
        .agg(
            student_count=("is_fail", "count"),
            failure_count=("is_fail", "sum"),
            failure_rate_pct=(
                "is_fail",
                lambda s: round(float(s.mean() * 100), 2) if len(s) else np.nan,
            ),
        )
    )

    pivot = (
        df.pivot_table(
            index="Attendance_Category",
            columns="Study_Hours_Category",
            values="is_fail",
            aggfunc="mean",
            margins=True,
            margins_name="All",
            observed=False,
        )
        .reindex(index=ALL_LABELS, columns=ALL_LABELS)
        .mul(100)
        .round(2)
    )

    return {
        "grouped_summary": grouped,
        "failure_rate_pivot": pivot,
        "attendance_cutoffs": {"Low": "< 75%", "Medium": "75% to 85%", "High": "> 85%"},
        "study_hour_cutoffs": {
            "Low": f"< {study_low_max:g}",
            "Medium": f"{study_low_max:g} to {study_med_max:g}",
            "High": f"> {study_med_max:g}",
        },
        "failure_definition": failure_rule,
    }



def analyze_student_improvement(data):
    """
    Q9:Wide-to-Long Academic Attribute Ranking via Melt
    """

    required_columns = [
        "Student_ID",
        "Study_Hours_per_Week",
        "Attendance_Rate",
        "Past_Exam_Scores",
        "Final_Exam_Score"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing required column: {column}")

    df = data.copy()

    df["Score_Improvement"] = (
        df["Final_Exam_Score"] - df["Past_Exam_Scores"]
    )

    long_data = pd.melt(
        df,
        id_vars=["Student_ID", "Score_Improvement"],
        value_vars=[
            "Study_Hours_per_Week",
            "Attendance_Rate",
            "Past_Exam_Scores"
        ],
        var_name="Metric",
        value_name="Value"
    )

    metric_summary = (
        long_data.groupby("Metric")["Value"].agg(["mean", "min", "max"]).round(2)
    )

    top_five = (
        df.nlargest(5, "Score_Improvement")[
            [
                "Student_ID",
                "Past_Exam_Scores",
                "Final_Exam_Score",
                "Score_Improvement"
            ]
        ].reset_index(drop=True)
    )

    return {
        "long_data": long_data,
        "metric_summary": metric_summary,
        "top_five_students": top_five
    }
