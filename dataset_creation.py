import pandas as pd
import numpy as np

df = pd.read_csv("real_consumer_hourly.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")
df = df.head(8760)
print(df.shape)

base = df["electricity_load_kW"].values
timestamps = df["timestamp"].values

np.random.seed(42)
all_data = []
for i in range(1, 361):
    if i == 1:
        load = base.copy()
        origin = "real"
    else:
        load = base * np.random.uniform(0.5, 1.5) * np.random.normal(1, 0.1, 8760)
        load = np.clip(load, 0.01, None)
        origin = "synthetic"
    part = pd.DataFrame({
        "timestamp": timestamps,
        "entity_id": f"CONS_{i:04d}",
        "parent_entity_id": f"DT_{(i - 1) // 20 + 1:03d}",
        "electricity_load_kW": load,
        "data_origin": origin
    })
    all_data.append(part)
consumers = pd.concat(all_data, ignore_index=True)
print(consumers.shape)
print(consumers["entity_id"].nunique())
print(consumers["parent_entity_id"].nunique())

dt = consumers.groupby(["timestamp", "parent_entity_id"], as_index=False)["electricity_load_kW"].sum()
dt["electricity_load_kW"] = dt["electricity_load_kW"] * 1.03
dt = dt.rename(columns={"parent_entity_id": "entity_id"})
feeder_map = {f"DT_{i:03d}": f"FDR_{(i - 1) // 3 + 1:02d}" for i in range(1, 19)}
dt["parent_entity_id"] = dt["entity_id"].map(feeder_map)
dt["data_origin"] = "synthetic"
dt = dt[["timestamp", "entity_id", "parent_entity_id", "electricity_load_kW", "data_origin"]]
dt = dt.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
print(dt.shape)

feeder = dt.groupby(["timestamp", "parent_entity_id"], as_index=False)["electricity_load_kW"].sum()
feeder["electricity_load_kW"] = feeder["electricity_load_kW"] * 1.02
feeder = feeder.rename(columns={"parent_entity_id": "entity_id"})
sub_map = {f"FDR_{i:02d}": f"SUB_{(i - 1) // 3 + 1:02d}" for i in range(1, 7)}
feeder["parent_entity_id"] = feeder["entity_id"].map(sub_map)
feeder["data_origin"] = "synthetic"
feeder = feeder[["timestamp", "entity_id", "parent_entity_id", "electricity_load_kW", "data_origin"]]
feeder = feeder.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
print(feeder.shape)

substation = feeder.groupby(["timestamp", "parent_entity_id"], as_index=False)["electricity_load_kW"].sum()
substation["electricity_load_kW"] = substation["electricity_load_kW"] * 1.015
substation = substation.rename(columns={"parent_entity_id": "entity_id"})
substation["parent_entity_id"] = ""
substation["data_origin"] = "synthetic"
substation = substation[["timestamp", "entity_id", "parent_entity_id", "electricity_load_kW", "data_origin"]]
substation = substation.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
print(substation.shape)

for data in [consumers, dt, feeder, substation]:
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["hour"] = data["timestamp"].dt.hour
    data["weekday"] = data["timestamp"].dt.weekday
    data["month"] = data["timestamp"].dt.month
    data["is_weekend"] = (data["weekday"] >= 5).astype(int)
    print(data.shape)
    print(data.head())

consumers.to_csv("consumer_load.csv", index=False)
dt.to_csv("dt_load.csv", index=False)
feeder.to_csv("feeder_load.csv", index=False)
substation.to_csv("substation_load.csv", index=False)
print("Saved all datasets")
