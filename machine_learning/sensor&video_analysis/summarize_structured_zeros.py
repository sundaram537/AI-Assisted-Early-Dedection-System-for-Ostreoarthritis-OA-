
import pandas as pd

df = pd.read_csv(r"outputs\zero_record_details.csv")

channels = ["Data_7", "Data_8", "Data_9", "Data_11"]

data = df[df["channel"].isin(channels)].copy()

print("========== STRUCTURED ZERO AUDIT ==========")

print("\nAffected participants by activity:")

print(
    data.groupby("activity")["participant"]
    .nunique()
    .to_string()
)

print("\nAffected participants:")

participants = sorted(
    data["participant"].unique(),
    key=lambda x: int(x.replace("Patient ", ""))
)

for participant in participants:
    subset = data[data["participant"] == participant]

    print(
        participant,
        "| Activities:", sorted(subset["activity"].unique()),
        "| Channels:", sorted(subset["channel"].unique()),
        "| Records:", len(subset)
    )

print("\n========== RECORD PATTERN ==========")

print(
    data[
        [
            "participant",
            "activity",
            "channel",
            "sequence_length",
            "zero_positions"
        ]
    ].to_string(index=False)
)
