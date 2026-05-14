import pandas as pd
from database import *
from fuzzification import *
from models import *

df = pd.read_csv("data/cardio_train.csv", sep=";")

df["age"] = df["age"] // 365
df["bmi"] = df["weight"] / ((df["height"]/100)**2)

create_tables()

df = apply_fuzzification(df)

df_model = df[[
    "age","gender","other_factors",
    "bmi","ap_hi","ap_lo","cholesterol","gluc",
    "target_fuzzy"
]]

conn = create_connection()

df_model.to_sql("processed_data", conn, if_exists="replace", index=False)

results_all = []

for m in ["GNB","SVM","AdaBoost","DT","KNN","RF","GB"]:
    _, res = train_single_model(df_model, m)
    res["model"] = m
    results_all.append(res)

pd.DataFrame(results_all).to_sql("results", conn, if_exists="replace", index=False)

conn.close()

print("✔ Veriler ve sonuçlar DB'ye kaydedildi")