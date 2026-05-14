# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd

from fuzzification import apply_fuzzification
from models import train_single_model

st.set_page_config(layout="wide")

st.title("🧠 Fuzzy Three-Valued Logic Dashboard")

df = pd.read_csv("data/cardio_train.csv", sep=";")
df["age"] = df["age"] // 365
df["bmi"] = df["weight"] / ((df["height"]/100)**2)

df = apply_fuzzification(df)

df_model = df[[
    "age","gender","other_factors",
    "bmi","ap_hi","ap_lo","cholesterol","gluc",
    "target_fuzzy"
]]

model_name = st.sidebar.selectbox(
    "Algoritma Seç",
    ["GNB","SVM","AdaBoost","DT","KNN","RF","GB"]
)

model, metrics = train_single_model(df_model, model_name)

st.subheader(f"{model_name} Performans")

c1,c2,c3 = st.columns(3)
c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
c2.metric("Precision", f"{metrics['precision']:.4f}")
c3.metric("Time", f"{metrics['time']:.4f}")

st.subheader("Tahmin")

age = st.slider("Yaş",20,80)
gender = st.selectbox("Cinsiyet",[1,2])
smoke = st.selectbox("Sigara",[0,1])
alco = st.selectbox("Alkol",[0,1])
active = st.selectbox("Aktif",[0,1])

ap_hi = st.slider("Büyük Tansiyon",90,180)
ap_lo = st.slider("Küçük Tansiyon",60,120)

chol = st.selectbox("Kolesterol",[1,2,3])
gluc = st.selectbox("Glukoz",[1,2,3])

weight = st.slider("Kilo",40,120)
height = st.slider("Boy",140,200)

active_neg = 1 - active

if smoke == alco == active_neg == 0:
    other = 0
elif smoke == alco == active_neg == 1:
    other = 1
else:
    other = 0.5

bmi = weight / ((height/100)**2)

if st.button("Tahmin Et"):

    input_df = pd.DataFrame([[
        age, gender, other, bmi, ap_hi, ap_lo, chol, gluc
    ]], columns=[
        "age","gender","other_factors","bmi","ap_hi","ap_lo","cholesterol","gluc"
    ])

    pred = model.predict(input_df)[0]

    label_map = {0:"Risk Yok", 2:"Risk Olabilir", 1:"Risk Var"}

    st.success(label_map[pred])

st.subheader("Model Karşılaştırma")

all_results = []

for m in ["GNB","SVM","AdaBoost","DT","KNN","RF","GB"]:
    _, res = train_single_model(df_model, m)
    res["model"] = m
    all_results.append(res)

df_results = pd.DataFrame(all_results)

st.dataframe(df_results)
st.bar_chart(df_results.set_index("model")[["accuracy","precision"]])