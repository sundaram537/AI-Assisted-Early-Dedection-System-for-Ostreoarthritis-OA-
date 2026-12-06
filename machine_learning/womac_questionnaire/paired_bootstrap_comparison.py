
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# PAIRED PARTICIPANT-LEVEL BOOTSTRAP COMPARISON
# Models:
# 1. Current WOMAC Baseline
# 2. Improved XGBoost
# 3. Delta XGBoost
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "reports" / "delta_model_predictions.csv"
OUTPUT_DIR = BASE_DIR / "reports"

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 95

MODEL_COLUMNS = {
    "Current WOMAC Baseline": "baseline_current_score",
    "Improved XGBoost": "improved_predicted_womac",
    "Delta XGBoost": "delta_predicted_womac",
}

ACTUAL_COLUMN = "actual_womac"
SUBJECT_COLUMN = "subjectkey"

COMPARISONS = [
    ("Delta XGBoost", "Improved XGBoost"),
    ("Delta XGBoost", "Current WOMAC Baseline"),
    ("Improved XGBoost", "Current WOMAC Baseline"),
]


def calculate_metrics(actual, predicted):
    errors = predicted - actual

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
    }


def prepare_subject_aggregates(data):
    """
    Calculate per-participant sufficient statistics.
    Resampling participants preserves all records belonging
    to each selected participant.
    """

    models = list(MODEL_COLUMNS.keys())

    subjects = sorted(data[SUBJECT_COLUMN].unique())

    count = []
    abs_errors = {model: [] for model in models}
    squared_errors = {model: [] for model in models}

    grouped = data.groupby(SUBJECT_COLUMN, sort=True)

    for subject in subjects:
        participant = grouped.get_group(subject)

        actual = participant[ACTUAL_COLUMN].to_numpy(dtype=float)

        count.append(len(actual))

        for model, column in MODEL_COLUMNS.items():
            predicted = participant[column].to_numpy(dtype=float)
            errors = predicted - actual

            abs_errors[model].append(np.abs(errors).sum())
            squared_errors[model].append((errors ** 2).sum())

    return (
        np.asarray(subjects),
        np.asarray(count, dtype=float),
        {
            model: np.asarray(abs_errors[model], dtype=float)
            for model in models
        },
        {
            model: np.asarray(squared_errors[model], dtype=float)
            for model in models
        },
    )


def run_bootstrap(data, group_name, rng):
    models = list(MODEL_COLUMNS.keys())

    subjects, counts, abs_errors, squared_errors = (
        prepare_subject_aggregates(data)
    )

    number_of_subjects = len(subjects)

    if number_of_subjects < 2:
        print(f"Skipping {group_name}: insufficient participants.")
        return [], []

    print(
        f"\n{group_name}: {len(data)} records, "
        f"{number_of_subjects} participants"
    )

    # Original sample metrics
    point_metrics = {}

    for model in models:
        point_metrics[model] = calculate_metrics(
            data[ACTUAL_COLUMN].to_numpy(dtype=float),
            data[MODEL_COLUMNS[model]].to_numpy(dtype=float),
        )

    # Bootstrap storage
    bootstrap_metrics = {
        model: {"MAE": [], "RMSE": []}
        for model in models
    }

    bootstrap_differences = {
        (model_a, model_b): {"MAE": [], "RMSE": []}
        for model_a, model_b in COMPARISONS
    }

    # Participant-level cluster bootstrap
    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_indices = rng.integers(
            low=0,
            high=number_of_subjects,
            size=number_of_subjects,
        )

        total_records = counts[sampled_indices].sum()

        current_metrics = {}

        for model in models:

            total_absolute_error = (
                abs_errors[model][sampled_indices].sum()
            )

            total_squared_error = (
                squared_errors[model][sampled_indices].sum()
            )

            mae = total_absolute_error / total_records
            rmse = np.sqrt(total_squared_error / total_records)

            current_metrics[model] = {
                "MAE": mae,
                "RMSE": rmse,
            }

            bootstrap_metrics[model]["MAE"].append(mae)
            bootstrap_metrics[model]["RMSE"].append(rmse)

        # Paired model differences on exactly the same sample
        for model_a, model_b in COMPARISONS:

            for metric in ["MAE", "RMSE"]:

                difference = (
                    current_metrics[model_a][metric]
                    - current_metrics[model_b][metric]
                )

                bootstrap_differences[
                    (model_a, model_b)
                ][metric].append(difference)

        if (iteration + 1) % 500 == 0:
            print(
                f"  Completed {iteration + 1}/"
                f"{BOOTSTRAP_ITERATIONS} iterations"
            )

    alpha = (100 - CONFIDENCE_LEVEL) / 2

    lower_percentile = alpha
    upper_percentile = 100 - alpha

    metric_results = []

    for model in models:
        for metric in ["MAE", "RMSE"]:

            values = np.asarray(
                bootstrap_metrics[model][metric]
            )

            lower, upper = np.percentile(
                values,
                [lower_percentile, upper_percentile],
            )

            metric_results.append({
                "group": group_name,
                "model": model,
                "metric": metric,
                "point_estimate": point_metrics[model][metric],
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                "participants": number_of_subjects,
                "records": len(data),
            })

    comparison_results = []

    for (model_a, model_b), metrics in bootstrap_differences.items():

        for metric in ["MAE", "RMSE"]:

            differences = np.asarray(metrics[metric])

            lower, upper = np.percentile(
                differences,
                [lower_percentile, upper_percentile],
            )

            point_difference = (
                point_metrics[model_a][metric]
                - point_metrics[model_b][metric]
            )

            comparison_results.append({
                "group": group_name,
                "model_A": model_a,
                "model_B": model_b,
                "metric": metric,
                "difference_A_minus_B": point_difference,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "probability_A_better_percent": (
                    np.mean(differences < 0) * 100
                ),
                "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                "participants": number_of_subjects,
                "records": len(data),
            })

    return metric_results, comparison_results


def main():

    print("=" * 65)
    print("PAIRED PARTICIPANT-LEVEL BOOTSTRAP COMPARISON")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        SUBJECT_COLUMN,
        ACTUAL_COLUMN,
        "transition",
        "current_group",
        "next_group",
        *MODEL_COLUMNS.values(),
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Convert prediction columns to numeric
    numeric_columns = [
        ACTUAL_COLUMN,
        *MODEL_COLUMNS.values(),
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data[SUBJECT_COLUMN] = (
        data[SUBJECT_COLUMN].astype(str)
    )

    data = data.dropna(
        subset=[SUBJECT_COLUMN, *numeric_columns]
    ).copy()

    if data.empty:
        raise ValueError("No valid prediction records found.")

    print(f"\nValid records: {len(data)}")
    print(
        "Unique participants:",
        data[SUBJECT_COLUMN].nunique()
    )

    rng = np.random.default_rng(RANDOM_SEED)

    groups = {
        "Overall": data.copy(),

        "Severe Entry": data[
            (data["current_group"] != "Severe")
            & (data["next_group"] == "Severe")
        ].copy(),

        "Stable Severe": data[
            data["transition"] == "Severe -> Severe"
        ].copy(),
    }

    all_metric_results = []
    all_comparison_results = []

    for group_name, group_data in groups.items():

        if group_data.empty:
            print(f"\nSkipping empty group: {group_name}")
            continue

        metric_results, comparison_results = run_bootstrap(
            group_data,
            group_name,
            rng,
        )

        all_metric_results.extend(metric_results)
        all_comparison_results.extend(comparison_results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_file = (
        OUTPUT_DIR / "paired_bootstrap_model_metrics.csv"
    )

    comparisons_file = (
        OUTPUT_DIR / "paired_bootstrap_comparisons.csv"
    )

    pd.DataFrame(all_metric_results).to_csv(
        metrics_file, index=False
    )

    pd.DataFrame(all_comparison_results).to_csv(
        comparisons_file, index=False
    )

    print("\n" + "=" * 65)
    print("BOOTSTRAP COMPARISON COMPLETED")
    print("=" * 65)

    print("\nMODEL METRICS:")
    print(pd.DataFrame(all_metric_results).to_string(index=False))

    print("\nPAIRED COMPARISONS:")
    print(
        pd.DataFrame(all_comparison_results).to_string(
            index=False
        )
    )

    print("\nSaved reports:")
    print(metrics_file)
    print(comparisons_file)

    print("\nInterpretation:")
    print("- Negative difference means Model A has lower error.")
    print("- Positive difference means Model B has lower error.")
    print(
        "- If the 95% CI includes zero, the comparison "
        "does not establish a clear difference."
    )
    print(
        "- These intervals measure test-sample uncertainty, "
        "not external clinical validity."
    )


if __name__ == "__main__":
    main()
