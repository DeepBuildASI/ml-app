import streamlit as st
import joblib
import numpy as np

@st.cache_resource
def load(p): return joblib.load(p)

diabetes = load("diabetes_model.pkl")
iris = load("iris_model.pkl")

st.title("🧠 My ML Models")
tab1, tab2 = st.tabs(["🩺 Diabetes", "🌸 Iris"])

with tab1:
    st.subheader("Diabetes Prediction")
    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("Pregnancies", 0, 20, 1)
        glu  = st.number_input("Glucose", 0, 250, 120)
        bp   = st.number_input("BloodPressure", 0, 150, 70)
        skin = st.number_input("SkinThickness", 0, 100, 20)
    with c2:
        ins  = st.number_input("Insulin", 0, 900, 80)
        bmi  = st.number_input("BMI", 0.0, 70.0, 25.0)
        dpf  = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
        age  = st.number_input("Age", 1, 100, 30)

    if st.button("Predict Diabetes", use_container_width=True):
        X = np.array([[preg, glu, bp, skin, ins, bmi, dpf, age]])
        pred = diabetes.predict(X)[0]
        st.error("⚠️ Diabetic") if pred == 1 else st.success("✅ Not Diabetic")

with tab2:
    st.subheader("Iris Classification")
    c1, c2 = st.columns(2)
    with c1:
        sl = st.slider("Sepal Length", 4.0, 8.0, 5.8)
        sw = st.slider("Sepal Width", 2.0, 4.5, 3.0)
    with c2:
        pl = st.slider("Petal Length", 1.0, 7.0, 4.0)
        pw = st.slider("Petal Width", 0.1, 2.5, 1.3)

    if st.button("Predict Iris", use_container_width=True):
        pred = int(iris.predict(np.array([[sl, sw, pl, pw]]))[0])
        st.success(f"🌸 {['Setosa','Versicolor','Virginica'][pred]}")