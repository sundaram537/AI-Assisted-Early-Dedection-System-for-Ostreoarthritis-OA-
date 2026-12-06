
import ast
import os

import numpy as np
import pandas as pd


INPUT_FILE = (
    r"datasets\processed\Augmented_file_labeled.csv"
)

OUTPUT_FILE = (
    r"datasets\processed\sensor_features.csv"
)


def parse_sequence(value):
    """Convert a list-like CSV cell into a numeric array."""

    try:
        values = ast.literal_eval(str(value))
        signal = np.asarray(values, dtype=float).ravel()

        if len(signal) < 2:
            raise ValueError("Sequence has fewer than 2 samples.")

        if not np.all(np.isfinite(signal)):
            raise ValueError("Sequence contains non-finite values.")

        return signal

    except Exception as error:
        raise ValueError(
            f"Could not parse sensor sequence: {value}"
        ) from error


def extract_channel_features(signal):
    """Extract generic statistical and change features."""

    differences = np.diff(signal)

    return {
        "mean": np.mean(signal),
        "std": np.std(signal),
        "variance": np.var(signal),
        "min": np.min(signal),
        "max": np.max(signal),
        "range": np.ptp(signal),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "mean_absolute": np.mean(np.abs(signal)),
        "mean_square": np.mean(signal ** 2),
        "difference_mean_absolute": np.mean(
            np.abs(differences)
        ),
        "difference_std": np.std(differences),
        "difference_rms": np.sqrt(
            np.mean(differences ** 2)
        ),
    }


def main():

    print("Loading labeled sensor dataset...")

    df = pd.read_csv(INPUT_FILE)

    channel_columns = [
        f"Data_{i}" for i in range(1, 13)
    ]

    required_columns = (
        ["Name", "Gender", "Age", "BMI",
         "label", "health_label"]
        + channel_columns
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("Input records:", len(df))
    print("Participants:", df["Name"].nunique())

    feature_records = []

    for row_number, row in df.iterrows():

        record = {
            "Name": row["Name"],
            "Gender": row["Gender"],
            "Age": row["Age"],
            "BMI": row["BMI"],
            "activity": row["label"],
            "health_label": row["health_label"],
        }

        sequence_lengths = []

        for channel in channel_columns:

            signal = parse_sequence(row[channel])

            sequence_lengths.append(len(signal))

            features = extract_channel_features(signal)

            for feature_name, feature_value in features.items():

                column_name = (
                    f"{channel}_{feature_name}"
                )

                record[column_name] = feature_value

        # All 12 channels must be aligned.
        if len(set(sequence_lengths)) != 1:
            raise ValueError(
                f"Channel length mismatch at row {row_number}"
            )

        record["sequence_length"] = sequence_lengths[0]

        feature_records.append(record)

        if (row_number + 1) % 2000 == 0:
            print(
                f"Processed {row_number + 1} records..."
            )

    features_df = pd.DataFrame(feature_records)

    # Verify generated features.
    numeric_features = [
        col for col in features_df.columns
        if any(
            col.startswith(f"Data_{i}_")
            for i in range(1, 13)
        )
    ]

    if not np.isfinite(
        features_df[numeric_features].to_numpy()
    ).all():
        raise ValueError(
            "Generated features contain invalid values."
        )

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    features_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== FEATURE EXTRACTION REPORT ==========")

    print("Original records:", len(df))
    print("Processed records:", len(features_df))
    print("Unique participants:", features_df["Name"].nunique())
    print("Sensor channels:", len(channel_columns))
    print("Features per channel:", 12)
    print("Total sensor features:", len(numeric_features))

    print("\nSequence length distribution:")
    print(
        features_df["sequence_length"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nHealth label distribution:")
    print(
        features_df["health_label"]
        .value_counts()
        .to_string()
    )

    print("\nActivity distribution:")
    print(
        features_df["activity"]
        .value_counts()
        .to_string()
    )

    print("\nLargest absolute channel values:")

    maximum_values = {}

    for channel in channel_columns:

        maximum_values[channel] = max(
            np.max(np.abs(parse_sequence(value)))
            for value in df[channel]
        )

    print(
        pd.Series(maximum_values)
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nSaved feature dataset:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
