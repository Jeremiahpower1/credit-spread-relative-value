import pandas as pd
import os

os.makedirs("data/processed", exist_ok=True)

us = pd.read_csv("data/raw/us-hy.csv")
eu = pd.read_csv("data/raw/eu-hy.csv")

us = us.rename(columns={"observation_date": "date", "BAMLH0A0HYM2": "US-HY"})
eu = eu.rename(columns={"observation_date": "date", "BAMLHE00EHYIOAS": "EU-HY"})

us["date"] = pd.to_datetime(us["date"])
eu["date"] = pd.to_datetime(eu["date"])

us["US-HY"] = pd.to_numeric(us["US-HY"], errors="coerce")
eu["EU-HY"] = pd.to_numeric(eu["EU-HY"], errors="coerce")

merged = pd.merge(us, eu, on="date", how="inner").dropna()

merged["US-HY"] = (merged["US-HY"] * 100).round(2)
merged["EU-HY"] = (merged["EU-HY"] * 100).round(2)

merged.to_csv("data/processed/merged.csv", index=False)
print(merged.head())