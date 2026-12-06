
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "processed" / "longitudinal_womac_pairs.csv"
)

print("\n===== TARGET DISTRIBUTION =====")

target = df["target_womac_total"]

print("Zero scores:", (target == 0).sum())
print("Zero score percentage:", round((target == 0).mean() * 100, 2), "%")

print("\nScore groups:")

groups = pd.cut(
    target,
    bins=[-1, 0, 10, 20, 40, 60, 96],
    labels=["0", "1-10", "11-20", "21-40", "41-60", "61-96"]
)

print(groups.value_counts().sort_index())

print("\n===== CURRENT WOMAC SCORES =====")

pain = [f"pain_{i}" for i in range(1, 6)]
stiff = [f"stiffness_{i}" for i in range(1, 3)]
function = [f"function_{i}" for i in range(1, 18)]

df["current_pain"] = df[pain].sum(axis=1)
df["current_stiffness"] = df[stiff].sum(axis=1)
df["current_function"] = df[function].sum(axis=1)
df["current_total"] = (
    df["current_pain"]
    + df["current_stiffness"]
    + df["current_function"]
)

print(df[
    ["current_pain", "current_stiffness",
     "current_function", "current_total",
     "target_womac_total"]
].describe().round(2))

print("\n===== CORRELATION WITH TARGET =====")

print(
    df[[
        "current_pain",
        "current_stiffness",
        "current_function",
        "current_total",
        "target_womac_total"
    ]].corr()["target_womac_total"].round(3)
)

print("\nDiagnostics completed.")
