
import os
import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = "results/video_gait_full_inventory"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "participant_level_evaluation",
    "paired_participant_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "feature_separation_audit"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = [
    "left_knee",
    "right_knee",
    "bilateral"
]

# =========================================================
# FEATURE SELECTION
# =========================================================

def get_features(dataset_name, columns):

    if dataset_name == "left_knee":

        return [
            c for c in columns
            if c.startswith("left_independent_")
        ]

    elif dataset_name == "right_knee":

        return [
            c for c in columns
            if c.startswith("right_independent_")
        ]

    elif dataset_name == "bilateral":

        features = [
            c for c in columns
            if c.startswith("left_bilateral_")
            or c.startswith("right_bilateral_")
        ]

        features += [
            "left_right_mean_difference",
            "left_right_std_difference"
        ]

        return list(dict.fromkeys(features))

    raise ValueError("Unknown dataset")


# =========================================================
# BENJAMINI-HOCHBERG CORRECTION
# =========================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    if n == 0:
        return np.array([])

    order = np.argsort(p_values)

    ranked = p_values[order]

    adjusted = ranked * n / np.arange(1, n + 1)

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)

    result[order] = adjusted

    return result


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 85)
print("BINARY KOA FEATURE SEPARATION AND LEAKAGE AUDIT")
print("=" * 85)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required = [
    "group_id",
    "severity",
    "dataset"
]

for col in required:

    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df["severity"] = (
    df["severity"]
    .astype(str)
    .str.strip()
)

df["dataset"] = (
    df["dataset"]
    .astype(str)
    .str.strip()
)

df = df[
    df["severity"].isin(
        ["Healthy", "Early", "Moderate", "Severe"]
    )
].copy()

df["binary_label"] = np.where(
    df["severity"] == "Healthy",
    "Healthy",
    "KOA"
)

print("\nTotal records:", len(df))

print("\nOverall labels:")
print(df["binary_label"].value_counts())


# =========================================================
# STORAGE
# =========================================================

all_feature_results = []
all_duplicate_results = []
all_correlation_results = []
all_selection_results = []


# =========================================================
# DATASET LOOP
# =========================================================

for dataset_name in DATASETS:

    print("\n" + "=" * 85)
    print("DATASET:", dataset_name)
    print("=" * 85)

    data = df[
        df["dataset"] == dataset_name
    ].copy().reset_index(drop=True)

    if data.empty:
        raise ValueError(
            f"No records for {dataset_name}"
        )

    if data["group_id"].duplicated().any():
        raise ValueError(
            f"Duplicate group IDs in {dataset_name}"
        )

    features = get_features(
        dataset_name,
        data.columns
    )

    if not features:
        raise ValueError(
            f"No features found for {dataset_name}"
        )

    X = data[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = data["binary_label"].reset_index(drop=True)

    groups = (
        data["group_id"]
        .astype(str)
        .reset_index(drop=True)
    )

    valid_rows = X.notna().any(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    groups = groups.loc[valid_rows].reset_index(drop=True)

    healthy = X.loc[y == "Healthy"]
    koa = X.loc[y == "KOA"]

    print("Participants:", len(X))
    print("Features:", len(features))
    print("Healthy:", len(healthy))
    print("KOA:", len(koa))

    # =====================================================
    # FEATURE SELECTION AUDIT
    # =====================================================

    suspicious_words = [
        "severity",
        "label",
        "target",
        "group",
        "participant",
        "category",
        "dataset",
        "path",
        "sequence",
        "id"
    ]

    for feature in features:

        suspicious = any(
            word in feature.lower()
            for word in suspicious_words
        )

        all_selection_results.append({

            "dataset": dataset_name,
            "feature": feature,
            "numeric": pd.api.types.is_numeric_dtype(X[feature]),
            "suspicious_name": suspicious

        })

    # =====================================================
    # FEATURE-WISE SEPARATION
    # =====================================================

    p_values = []
    current_results = []

    for feature in features:

        healthy_values = healthy[feature].dropna()
        koa_values = koa[feature].dropna()

        if (
            len(healthy_values) < 2
            or len(koa_values) < 2
        ):
            continue

        healthy_mean = healthy_values.mean()
        koa_mean = koa_values.mean()

        healthy_median = healthy_values.median()
        koa_median = koa_values.median()

        healthy_std = healthy_values.std()
        koa_std = koa_values.std()

        try:

            _, p_value = mannwhitneyu(
                healthy_values,
                koa_values,
                alternative="two-sided"
            )

        except Exception:

            p_value = np.nan

        # Single-feature discrimination.
        combined_values = pd.concat(
            [healthy_values, koa_values]
        )

        combined_labels = np.concatenate([
            np.zeros(len(healthy_values)),
            np.ones(len(koa_values))
        ])

        if combined_values.nunique() > 1:

            raw_auc = roc_auc_score(
                combined_labels,
                combined_values.to_numpy()
            )

            separation_auc = max(
                raw_auc,
                1 - raw_auc
            )

        else:

            raw_auc = 0.5
            separation_auc = 0.5

        healthy_missing = (
            X.loc[y == "Healthy", feature]
            .isna()
            .mean()
        )

        koa_missing = (
            X.loc[y == "KOA", feature]
            .isna()
            .mean()
        )

        result = {

            "dataset": dataset_name,
            "feature": feature,

            "healthy_n": len(healthy_values),
            "koa_n": len(koa_values),

            "healthy_mean": healthy_mean,
            "koa_mean": koa_mean,

            "healthy_median": healthy_median,
            "koa_median": koa_median,

            "healthy_std": healthy_std,
            "koa_std": koa_std,

            "healthy_missing_rate": healthy_missing,
            "koa_missing_rate": koa_missing,

            "raw_auc": raw_auc,
            "separation_auc": separation_auc,

            "mann_whitney_p": p_value

        }

        current_results.append(result)
        p_values.append(p_value)

    # Multiple-testing correction.
    adjusted_p = benjamini_hochberg(p_values)

    for result, adjusted in zip(
        current_results,
        adjusted_p
    ):

        result["adjusted_p"] = adjusted

        all_feature_results.append(result)

    feature_table = pd.DataFrame(
        current_results
    )

    print("\nFEATURE SEPARATION:")
    print(
        feature_table[
            [
                "feature",
                "healthy_median",
                "koa_median",
                "separation_auc",
                "mann_whitney_p",
                "adjusted_p"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # =====================================================
    # EXACT DUPLICATE FEATURE VECTORS
    # =====================================================

    hashes = pd.util.hash_pandas_object(
        X.round(10),
        index=False
    )

    duplicate_data = pd.DataFrame({

        "hash": hashes,
        "group_id": groups,
        "actual_label": y

    })

    duplicate_groups = duplicate_data.groupby(
        "hash"
    )

    for hash_value, group in duplicate_groups:

        if len(group) <= 1:
            continue

        labels = group["actual_label"].unique()

        all_duplicate_results.append({

            "dataset": dataset_name,
            "hash": int(hash_value),
            "number_of_rows": len(group),
            "number_of_labels": len(labels),
            "labels": ";".join(labels),
            "group_ids": ";".join(
                group["group_id"].astype(str)
            ),
            "conflicting_labels": len(labels) > 1

        })

    # =====================================================
    # HIGHLY CORRELATED FEATURES
    # =====================================================

    correlation = X.corr(
        method="spearman"
    )

    for i in range(len(features)):

        for j in range(i + 1, len(features)):

            feature_a = features[i]
            feature_b = features[j]

            corr_value = correlation.loc[
                feature_a,
                feature_b
            ]

            if (
                pd.notna(corr_value)
                and abs(corr_value) >= 0.95
            ):

                all_correlation_results.append({

                    "dataset": dataset_name,
                    "feature_1": feature_a,
                    "feature_2": feature_b,
                    "spearman_correlation": corr_value

                })

    # =====================================================
    # DATASET SUMMARY
    # =====================================================

    print("\nExact duplicate feature-vector groups:",
          sum(
              1 for _, group in duplicate_groups
              if len(group) > 1
          )
    )

    print(
        "Highly correlated feature pairs:",
        sum(
            1 for row in all_correlation_results
            if row["dataset"] == dataset_name
        )
    )


# =========================================================
# SAVE OUTPUTS
# =========================================================

feature_output = pd.DataFrame(
    all_feature_results
)

duplicate_output = pd.DataFrame(
    all_duplicate_results
)

correlation_output = pd.DataFrame(
    all_correlation_results
)

selection_output = pd.DataFrame(
    all_selection_results
)

feature_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_separation_summary.csv"
    ),
    index=False
)

duplicate_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "duplicate_feature_vectors.csv"
    ),
    index=False
)

correlation_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "highly_correlated_features.csv"
    ),
    index=False
)

selection_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_selection_audit.csv"
    ),
    index=False
)

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 85)
print("FINAL FEATURE AUDIT SUMMARY")
print("=" * 85)

if not duplicate_output.empty:

    print("\nDuplicate feature vectors:")
    print(
        duplicate_output[
            [
                "dataset",
                "number_of_rows",
                "number_of_labels",
                "labels",
                "conflicting_labels"
            ]
        ].to_string(index=False)
    )

    conflicting = duplicate_output[
        duplicate_output["conflicting_labels"]
    ]

    print(
        "\nDuplicate groups with conflicting labels:",
        len(conflicting)
    )

else:

    print("\nNo exact duplicate feature vectors found.")

if not correlation_output.empty:

    print("\nHighly correlated feature pairs:")
    print(
        correlation_output.to_string(index=False)
    )

else:

    print("\nNo feature pairs with |Spearman correlation| >= 0.95.")

print("\nSuspicious feature names:")

print(
    selection_output[
        selection_output["suspicious_name"]
    ].to_string(index=False)
)

print("\nSaved audit results to:")
print(OUTPUT_DIR)

print("\nFEATURE SEPARATION AUDIT COMPLETED")
