import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os

from datetime import date

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Job Salary Prediction",
    page_icon="💰",
    layout="wide"
)

st.title("AI Job Salary Prediction")
st.subheader("Artificial Neural Network - Regression Model")

st.write(
    "Enter job-related information to predict the "
    "expected salary using our trained ANN model."
)

st.divider()


# ==========================================
# 2. LOAD MODEL AND PREPROCESSING OBJECTS
# ==========================================

@st.cache_resource
def load_objects():

    model = tf.keras.models.load_model("ann_model.keras")

    scaler = joblib.load("scaler.pkl")

    feature_names = joblib.load("feature_names.pkl")

    return model, scaler, feature_names


try:
    model, scaler, feature_names = load_objects()

    st.success("ANN model and preprocessing objects loaded successfully!")

except Exception as e:
    st.error("Error loading model or preprocessing files.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. USER INPUT FORM
# ==========================================

st.header("Enter Job Details")

with st.form("salary_prediction_form"):

    col1, col2 = st.columns(2)

    # Job Information
    with col1:

        st.subheader("Job Information")

        job_title = st.selectbox(
            "Job Title",
            [
                "AI Research Scientist",
                "AI Software Engineer",
                "AI Specialist",
                "NLP Engineer",
                "AI Consultant",
                "AI Architect",
                "Principal Data Scientist",
                "Data Analyst",
                "Autonomous Systems Engineer",
                "AI Product Manager",
                "Machine Learning Engineer",
                "Data Engineer",
                "Research Scientist",
                "ML Ops Engineer",
                "Robotics Engineer",
                "Head of AI",
                "Deep Learning Engineer",
                "Data Scientist",
                "Machine Learning Researcher",
                "Computer Vision Engineer"
            ]
        )

        experience_level = st.selectbox(
            "Experience Level",
            ["EN", "MI", "SE", "EX"]
        )

        employment_type = st.selectbox(
            "Employment Type",
            ["FT", "PT", "CT", "FL"]
        )

        company_size = st.selectbox(
            "Company Size",
            ["S", "M", "L"]
        )

        salary_currency = st.selectbox(
            "Salary Currency",
            ["USD", "EUR", "GBP"]
        )

        education_required = st.selectbox(
            "Education Required",
            ["Associate", "Bachelor", "Master", "PhD"]
        )

    # Company and Employee Information
    with col2:

        st.subheader("Company Information")

        company_location = st.selectbox(
            "Company Location",
            [
                "Australia", "Austria", "Canada", "China",
                "Denmark", "Finland", "France", "Germany",
                "India", "Ireland", "Israel", "Japan",
                "Netherlands", "Norway", "Singapore",
                "South Korea", "Sweden", "Switzerland",
                "United Kingdom", "United States"
            ]
        )

        employee_residence = st.selectbox(
            "Employee Residence",
            [
                "Australia", "Austria", "Canada", "China",
                "Denmark", "Finland", "France", "Germany",
                "India", "Ireland", "Israel", "Japan",
                "Netherlands", "Norway", "Singapore",
                "South Korea", "Sweden", "Switzerland",
                "United Kingdom", "United States"
            ]
        )

        industry = st.selectbox(
            "Industry",
            [
                "Automotive", "Consulting", "Education",
                "Energy", "Finance", "Gaming",
                "Government", "Healthcare", "Manufacturing",
                "Media", "Real Estate", "Retail",
                "Technology", "Telecommunications",
                "Transportation"
            ]
        )

        company_name = st.selectbox(
            "Company Name",
            [
                "Advanced Robotics",
                "AI Innovations",
                "Algorithmic Solutions",
                "Autonomous Tech",
                "Cognitive Computing",
                "Cloud AI Solutions",
                "DataVision Ltd",
                "DeepTech Ventures",
                "Digital Transformation LLC",
                "Future Systems",
                "Machine Intelligence Group",
                "Neural Networks Co",
                "Predictive Systems",
                "Quantum Computing Inc",
                "Smart Analytics",
                "TechCorp Inc"
            ]
        )

    st.divider()

    # Numerical Features
    st.subheader("Numerical Information")

    col3, col4 = st.columns(2)

    with col3:

        remote_ratio = st.selectbox(
            "Remote Ratio (%)",
            [0, 50, 100]
        )

        years_experience = st.number_input(
            "Years of Experience",
            min_value=0,
            max_value=19,
            value=3
        )

    with col4:

        job_description_length = st.number_input(
            "Job Description Length",
            min_value=500,
            max_value=2499,
            value=1000
        )

        benefits_score = st.number_input(
            "Benefits Score",
            min_value=5.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )

    st.divider()

    # Date Features
    st.subheader("Job Posting Information")

    col5, col6 = st.columns(2)

    with col5:
        posting_date = st.date_input(
            "Posting Date",
            value=date(2025, 1, 1)
        )

    with col6:
        application_deadline = st.date_input(
            "Application Deadline",
            value=date(2025, 2, 1)
        )

    submit = st.form_submit_button(
        "Predict Salary",
        use_container_width=True
    )


# ==========================================
# 4. PREPROCESS INPUT DATA
# ==========================================

if submit:

    if application_deadline < posting_date:

        st.error(
            "Application deadline cannot be earlier than posting date."
        )

    else:

        try:

            # Create input dataframe
            input_data = pd.DataFrame([{

                "job_title": job_title,
                "salary_currency": salary_currency,
                "experience_level": experience_level,
                "employment_type": employment_type,
                "company_location": company_location,
                "company_size": company_size,
                "employee_residence": employee_residence,
                "remote_ratio": remote_ratio,
                "required_skills": "",
                "education_required": education_required,
                "years_experience": years_experience,
                "industry": industry,
                "posting_date": posting_date,
                "application_deadline": application_deadline,
                "job_description_length": job_description_length,
                "benefits_score": benefits_score,
                "company_name": company_name

            }])

            # One-hot encoding for initial categorical columns
            input_data = pd.get_dummies(
                input_data,
                columns=[
                    "experience_level",
                    "employment_type",
                    "company_size"
                ],
                dtype=int
            )

            # Remove required skills
            input_data.drop(
                columns=["required_skills"],
                inplace=True
            )

            # Date feature engineering
            date_columns = [
                "posting_date",
                "application_deadline"
            ]

            for col in date_columns:

                input_data[col] = pd.to_datetime(
                    input_data[col],
                    errors="coerce"
                )

                input_data[col + "_year"] = (
                    input_data[col].dt.year
                )

                input_data[col + "_month"] = (
                    input_data[col].dt.month
                )

            # Calculate deadline days
            input_data["deadline_days"] = (
                input_data["application_deadline"]
                - input_data["posting_date"]
            ).dt.days

            # Drop original date columns
            input_data.drop(
                columns=date_columns,
                inplace=True
            )

            # One-hot encode remaining categorical columns
            categorical_columns = [
                "job_title",
                "salary_currency",
                "company_location",
                "employee_residence",
                "education_required",
                "industry",
                "company_name"
            ]

            input_data = pd.get_dummies(
                input_data,
                columns=categorical_columns,
                dtype=int
            )

            # Match training feature columns and order
            input_data = input_data.reindex(
                columns=feature_names,
                fill_value=0
            )

            # Scale input data
            input_scaled = scaler.transform(input_data)

            # ==================================
            # 5. ANN SALARY PREDICTION
            # ==================================

            prediction = model.predict(
                input_scaled,
                verbose=0
            )

            predicted_salary = float(prediction.flatten()[0])

            # ==================================
            # 6. DISPLAY PREDICTION
            # ==================================

            st.divider()

            st.header("Salary Prediction Result")

            st.success("Salary predicted successfully!")

            st.metric(
                label="Predicted Annual Salary (USD)",
                value=f"${predicted_salary:,.2f}"
            )

            st.write(
                "The predicted salary is generated "
                "using your trained ANN regression model."
            )

            with st.expander("View processed input details"):

                st.write(
                    "Processed feature count:",
                    input_data.shape[1]
                )

                st.dataframe(input_data)

        except Exception as e:

            st.error("An error occurred during salary prediction.")

            st.exception(e)


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Developed using Python, TensorFlow, "
    "Scikit-learn, Pandas and Streamlit."
)
