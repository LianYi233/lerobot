from pathlib import Path
import pyarrow.parquet as pq

root = Path("/data2/wyn/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot_v3.0/data")
pf = sorted(root.glob("chunk-*/*.parquet"))[0]

table = pq.read_table(pf, columns=["task", "task_index"])
data = table.to_pydict()

print("First parquet:", pf)
print("task type:", type(data["task"][0]), "value:", data["task"][0])
print("task_index type:", type(data["task_index"][0]), "value:", data["task_index"][0])
