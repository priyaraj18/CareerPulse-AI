
import os
import json
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="CareerPulse AI",
    page_icon="🎓",
    layout="wide"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #111b30;
}
.title {
    font-size: 40px;
    font-weight: 800;
    color: #60a5fa;
}
.subtitle {
    color: #94a3b8;
    font-size: 17px;
}
div[data-testid="stMetric"] {
    background: #17243b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263954;
}
</style>
""", unsafe_allow_html=True)

# ---------- MODEL ----------
if not os.path.exists("models/placement_model.pkl"):
    st.error("Model not found. Run python train_model.py first.")
    st.stop()

model = joblib.load("models/placement_model.pkl")

# ---------- RECOMMENDATIONS ----------
def get_recommendations(data):
    suggestions = []

    if data["cgpa"] < 7:
        suggestions.append(
            "Improve CGPA and strengthen core academic subjects."
        )

    if data["coding_score"] < 60:
        suggestions.append(
            "Practice Data Structures, Algorithms and coding problems."
        )

    if data["communication"] < 60:
        suggestions.append(
            "Practice English speaking, presentations and mock interviews."
        )

    if data["aptitude"] < 60:
        suggestions.append(
            "Improve quantitative aptitude and logical reasoning."
        )

    if data["internships"] == 0:
        suggestions.append(
            "Apply for internships to gain practical experience."
        )

    if data["projects"] < 3:
        suggestions.append(
            "Build at least 3 practical projects and upload them to GitHub."
        )

    if data["certifications"] < 2:
        suggestions.append(
            "Complete relevant technical certifications."
        )

    if not suggestions:
        suggestions.append(
            "Great profile! Keep practicing interviews and building advanced projects."
        )

    return suggestions


# ---------- SIDEBAR ----------
st.sidebar.title("🎓 CareerPulse AI")
st.sidebar.caption("Smart Placement Intelligence")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Placement Predictor",
        "Skill Gap Analyzer",
        "Model Insights"
    ]
)

st.sidebar.divider()
st.sidebar.success("Random Forest Model Active")
st.sidebar.caption("Machine Learning Project")

# ---------- HEADER ----------
st.markdown(
    '<div class="title">CareerPulse AI 🚀</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Placement Prediction & Skill Gap Analyzer</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------- DASHBOARD ----------
if page == "Dashboard":

    st.header("Welcome to CareerPulse AI")

    st.write(
        "An intelligent platform that analyzes student profiles, "
        "predicts placement outcomes and identifies skill gaps."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Algorithm", "Random Forest")
    col2.metric("Dataset Records", "1,500")
    col3.metric("Model Accuracy", "90%")

    st.subheader("Platform Features")

    c1, c2 = st.columns(2)

    with c1:
        st.info("🎯 Placement Prediction")
        st.info("📊 Student Performance Analysis")

    with c2:
        st.info("🧠 Skill Gap Analyzer")
        st.info("💡 Career Recommendations")

    st.subheader("How it works")

    st.write("1. Enter academic and technical details.")
    st.write("2. ML model analyzes the student profile.")
    st.write("3. View predicted placement outcome.")
    st.write("4. Get personalized improvement suggestions.")

    st.warning(
        "Academic demonstration: The current model uses synthetic "
        "data and does not guarantee actual placement outcomes."
    )


# ---------- PLACEMENT PREDICTOR ----------
elif page == "Placement Predictor":

    st.header("🎯 Placement Prediction")

    st.write("Enter your details below.")

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:
            cgpa = st.slider("CGPA", 4.0, 10.0, 7.5, 0.1)

            internships = st.number_input(
                "Number of Internships",
                0, 10, 1
            )

            projects = st.number_input(
                "Number of Projects",
                0, 15, 3
            )

            coding = st.slider(
                "Coding Skills",
                0, 100, 70
            )

        with col2:
            communication = st.slider(
                "Communication Skills",
                0, 100, 65
            )

            aptitude = st.slider(
                "Aptitude Score",
                0, 100, 70
            )

            certifications = st.number_input(
                "Certifications",
                0, 20, 2
            )

        submit = st.form_submit_button(
            "🚀 Predict Placement",
            use_container_width=True
        )

    if submit:

        student = {
            "cgpa": cgpa,
            "internships": internships,
            "projects": projects,
            "coding_score": coding,
            "communication": communication,
            "aptitude": aptitude,
            "certifications": certifications
        }

        input_data = pd.DataFrame([student])

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        placement_probability = probabilities[
            list(model.classes_).index(1)
        ] * 100

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.success("Placement: Positive Prediction")
            else:
                st.error("Placement: Negative Prediction")

        with col2:
            st.metric(
                "Predicted Placement Probability",
                f"{placement_probability:.2f}%"
            )

        st.progress(float(placement_probability / 100))

        st.subheader("Student Skill Analysis")

        skill_data = pd.DataFrame({
            "Skill": ["Coding", "Communication", "Aptitude"],
            "Score": [coding, communication, aptitude]
        })

        st.bar_chart(
            skill_data.set_index("Skill")
        )

        st.subheader("Personalized Career Recommendations")

        for i, recommendation in enumerate(
            get_recommendations(student), 1
        ):
            st.info(f"{i}. {recommendation}")

        st.caption(
            "Probability is a model score based on synthetic training data, "
            "not a verified real-world placement probability."
        )


# ---------- SKILL GAP ANALYZER ----------
elif page == "Skill Gap Analyzer":

    st.header("🧠 Skill Gap Analyzer")

    st.write("Compare your current profile with illustrative target levels.")

    coding = st.slider("Coding Skill", 0, 100, 55)
    communication = st.slider("Communication", 0, 100, 60)
    aptitude = st.slider("Aptitude", 0, 100, 50)
    projects = st.slider("Projects Completed", 0, 10, 2)
    cgpa = st.slider("CGPA", 4.0, 10.0, 7.0)

    targets = {
        "Coding": 80,
        "Communication": 75,
        "Aptitude": 75,
        "Projects": 5,
        "CGPA": 8
    }

    current = {
        "Coding": coding,
        "Communication": communication,
        "Aptitude": aptitude,
        "Projects": projects,
        "CGPA": cgpa
    }

    gaps = {
        skill: max(0, targets[skill] - current[skill])
        for skill in targets
    }

    st.subheader("Your Skill Gap Report")

    gap_df = pd.DataFrame({
        "Skill": list(gaps.keys()),
        "Gap": list(gaps.values())
    })

    st.bar_chart(gap_df.set_index("Skill"))

    for skill, gap in gaps.items():
        if gap > 0:
            st.warning(f"{skill}: Improvement needed ({gap:.1f})")
        else:
            st.success(f"{skill}: Target achieved!")

    st.caption(
        "These are illustrative project targets, not official employer requirements."
    )


# ---------- MODEL INSIGHTS ----------
elif page == "Model Insights":

    st.header("📈 Model Performance & Analytics")

    if os.path.exists("models/metrics.json"):

        with open("models/metrics.json") as file:
            metrics = json.load(file)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        c2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        c3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
        c4.metric("F1 Score", f"{metrics['f1_score'] * 100:.1f}%")

        st.subheader("Feature Importance")

        importance = pd.DataFrame({
            "Feature": model.feature_names_in_,
            "Importance": model.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance.set_index("Feature")
        )

        st.subheader("Confusion Matrix")

        matrix = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual Not Placed", "Actual Placed"],
            columns=["Predicted Not Placed", "Predicted Placed"]
        )

        st.dataframe(matrix, use_container_width=True)

    else:
        st.warning("Model metrics not found. Train the model first.")

    st.caption(
        "Model evaluation is based on a held-out test set from synthetic data."
    )


# ---------- FOOTER ----------
st.divider()

st.caption(
    "CareerPulse AI | Smart Placement Prediction & Skill Gap Analyzer | "
    "Machine Learning Academic Project"
)
