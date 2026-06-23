import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATASET_ROOT = Path("/data2/wyn/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot_v3.0")
STATS_PATH = DATASET_ROOT / "meta" / "stats.json"

# 找到所有 parquet 数据文件
parquet_files = sorted((DATASET_ROOT / "data").glob("chunk-*/*.parquet"))
if not parquet_files:
    raise FileNotFoundError(f"No parquet files found under {DATASET_ROOT / 'data'}")

all_actions = []
all_states = []

for pf in parquet_files:
    table = pq.read_table(pf, columns=["action", "observation.state"])
    data = table.to_pydict()

    # 每个元素应是一个 list / array
    actions = np.asarray(data["action"], dtype=np.float32)
    states = np.asarray(data["observation.state"], dtype=np.float32)

    if actions.ndim != 2:
        raise ValueError(f"{pf}: action shape is {actions.shape}, expected [N, D]")
    if states.ndim != 2:
        raise ValueError(f"{pf}: observation.state shape is {states.shape}, expected [N, D]")

    all_actions.append(actions)
    all_states.append(states)

all_actions = np.concatenate(all_actions, axis=0)
all_states = np.concatenate(all_states, axis=0)

action_q01 = np.quantile(all_actions, 0.01, axis=0).tolist()
action_q99 = np.quantile(all_actions, 0.99, axis=0).tolist()

state_q01 = np.quantile(all_states, 0.01, axis=0).tolist()
state_q99 = np.quantile(all_states, 0.99, axis=0).tolist()

with open(STATS_PATH, "r", encoding="utf-8") as f:
    stats = json.load(f)

if "action" not in stats:
    raise KeyError("'action' not found in stats.json")
if "observation.state" not in stats:
    raise KeyError("'observation.state' not found in stats.json")

stats["action"]["q01"] = action_q01
stats["action"]["q99"] = action_q99

stats["observation.state"]["q01"] = state_q01
stats["observation.state"]["q99"] = state_q99

backup_path = STATS_PATH.with_suffix(".json.bak_manual_quantiles")
with open(backup_path, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

with open(STATS_PATH, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print("Wrote q01/q99 to:")
print("  action")
print("  observation.state")
print(f"Updated: {STATS_PATH}")
print(f"Backup : {backup_path}")
print("action q01:", action_q01)
print("action q99:", action_q99)
print("state q01 :", state_q01)
print("state q99 :", state_q99)
