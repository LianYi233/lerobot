from collections import defaultdict
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("/data2/wyn/datasets/HuggingFaceVLA/libero")


print('loaded.')

episode_to_task = {}
task_counts = defaultdict(int)

for i in range(len(dataset)):
    sample = dataset[i]
    ep = int(sample["episode_index"])
    if ep not in episode_to_task:
        task_text = sample["task"]
        task_index = int(sample["task_index"])
        episode_to_task[ep] = (task_index, task_text)
        task_counts[(task_index, task_text)] += 1

print("Unique tasks in HuggingFaceVLA/libero:\n")
for task_index, task_text in sorted(task_counts.keys(), key=lambda x: x[0]):
    print(f"task_index={task_index:2d} | task={task_text}")
