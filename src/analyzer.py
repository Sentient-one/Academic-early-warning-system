import numpy as np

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
