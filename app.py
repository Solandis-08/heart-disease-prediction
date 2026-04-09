import streamlit as st
import pandas as pd
import joblib

model=joblib.load("LogisticRegression_heart_model.pkl")
scaler=joblib.load("heart_model_scaler.pkl")
expected_columns=joblib.load("heart_columns.pkl")

st.title("Heart stroke prediction by Divyanka")
st.markdown("Provide the following details")

age=st.slider("Age", 18, 100, 40)
sex=st.selectbox("SEX",['M', 'F'])
chest_pain=st.selectbox("Chest Pain Type", ['ATA', 'NAP', 'TA', 'ASY'])
resting_bp=st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol=st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs=st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0,1])
resting_ecg=st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr=st.slider("Max Heart Rate", 60, 220, 150)
excercise_angina=st.selectbox("Excercise-Induced Angina", ["Y", "N"])
oldpeak=st.slider("Oldpeak (ST Depression)",0.0, 6.0, 1.0)
st_slope=st.selectbox("ST Slope", ["Up", "Flat", "Down"])


if st.button("Predict"):

    # Step 1: Create base numeric data
    input_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak
    }

    # Step 2: Proper ONE-HOT ENCODING (VERY IMPORTANT)

    # Sex
    input_data["Sex_M"] = 1 if sex == 'M' else 0

    # Chest Pain
    input_data["ChestPainType_ATA"] = 1 if chest_pain == 'ATA' else 0
    input_data["ChestPainType_NAP"] = 1 if chest_pain == 'NAP' else 0
    input_data["ChestPainType_TA"] = 1 if chest_pain == 'TA' else 0
    input_data["ChestPainType_ASY"] = 1 if chest_pain == 'ASY' else 0

    # ECG
    input_data["RestingECG_Normal"] = 1 if resting_ecg == 'Normal' else 0
    input_data["RestingECG_ST"] = 1 if resting_ecg == 'ST' else 0
    input_data["RestingECG_LVH"] = 1 if resting_ecg == 'LVH' else 0

    # Exercise Angina (FIX SPELLING)
    input_data["ExerciseAngina_Y"] = 1 if excercise_angina == 'Y' else 0

    # ST Slope
    input_data["ST_Slope_Up"] = 1 if st_slope == 'Up' else 0
    input_data["ST_Slope_Flat"] = 1 if st_slope == 'Flat' else 0
    input_data["ST_Slope_Down"] = 1 if st_slope == 'Down' else 0

    # Step 3: Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Step 4: Match training columns
    input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    # 🔍 DEBUG (VERY IMPORTANT FOR YOU)
    st.write("Processed Input:")
    st.write(input_df)

    # Step 5: Scale
    scaled_input = scaler.transform(input_df)

    # Step 6: Get probability
    prob = model.predict_proba(scaled_input)[0][1]

    st.write("Probability:", prob)

    # Step 7: Apply threshold
    if prob > 0.3:
        st.error(f"⚠️ High Risk ({prob:.2f})")
    else:
        st.success(f"✅ Low Risk ({prob:.2f})")  
    
