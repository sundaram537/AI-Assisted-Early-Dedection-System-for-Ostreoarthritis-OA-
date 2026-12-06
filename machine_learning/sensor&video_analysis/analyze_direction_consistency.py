
import pandas as pd

INPUT_FILE = (
    "results/video_gait_10_index_pilot_independent/"
    "model_evaluation/oof_predictions.csv"
)

OUTPUT_DIR = (
    "results/video_gait_10_index_pilot_independent/"
    "model_evaluation"
)

df = pd.read_csv(INPUT_FILE)

all_results = []

for (dataset, model), part in df.groupby(
    ["dataset", "model"]
):

    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("MODEL:", model)
    print("=" * 65)

    group_rows = []

    for group_id, group in part.groupby("group_id"):

        actual_values = group["actual"].unique()
        predictions = group["predicted"].astype(str).unique()

        if len(actual_values) != 1:
            raise ValueError(
                "Inconsistent actual labels: " + str(group_id)
            )

        number_of_videos = len(group)

        if number_of_videos == 1:
            status = "Single video"
            agreement = None

        elif len(predictions) == 1:
            status = "Two-video agreement"
            agreement = True

        else:
            status = "Two-video disagreement"
            agreement = False

        group_rows.append({
            "dataset": dataset,
            "model": model,
            "group_id": group_id,
            "actual": actual_values[0],
            "number_of_videos": number_of_videos,
            "status": status,
            "direction_agreement": agreement
        })

    result = pd.DataFrame(group_rows)

    print("\nGroup status:")
    print(result["status"].value_counts().to_string())

    paired = result[
        result["number_of_videos"] == 2
    ]

    if len(paired):

        agreement_count = (
            paired["direction_agreement"] == True
        ).sum()

        disagreement_count = (
            paired["direction_agreement"] == False
        ).sum()

        agreement_rate = agreement_count / len(paired)

        print("\nTWO-VIDEO GROUP ANALYSIS")
        print("Two-video groups:", len(paired))
        print("Agreeing groups:", agreement_count)
        print("Disagreeing groups:", disagreement_count)
        print("Directional agreement rate:", round(agreement_rate, 4))

        print("\nAgreement by actual class:")

        class_report = (
            paired.groupby("actual")["direction_agreement"]
            .agg(["sum", "count", "mean"])
        )

        print(class_report.to_string())

    else:
        print("\nNo two-video groups available.")

    all_results.append(result)

final = pd.concat(
    all_results,
    ignore_index=True
)

output_file = (
    OUTPUT_DIR + "/direction_consistency_report.csv"
)

final.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("Directional consistency analysis completed.")
