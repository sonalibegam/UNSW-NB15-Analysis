import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_parquet(
    "UNSW_NB15_training-set.parquet"
)

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nInfo:")
print(df.info())

print("\n--- Step 4: Label Value Counts ---")
print(df["label"].value_counts())

print("\n--- Step 5: Attack Categories Value Counts ---")
print(df["attack_cat"].value_counts())

print(df.describe())




df["attack_cat"].value_counts().plot(kind="bar")

plt.show()