
# LeRobot 最小可运行版 `vla_adapter` policy

> [!WARNING]
> 这是历史最小骨架，不是当前 Factory 使用的实现。当前训练逻辑和 3,000-step 命令请参阅
> `src/lerobot/policies/vla_adapter/README.md`。本目录没有实现独立 Action Prior 预训练流程。

这是一套**最小骨架**，目标是让你在 LeRobot 里新增一个独立 policy 类型，
先跑通训练 / 推理 / 真机 `select_action()` 接口，再逐步把你当前 VLA-Adapter 的真实 backbone、
多层 hidden states、完整 loss 和 checkpoint 映射替换进去。

## 包含文件
- `src/lerobot/policies/vla_adapter/configuration_vla_adapter.py`
- `src/lerobot/policies/vla_adapter/modeling_vla_adapter.py`
- `src/lerobot/policies/vla_adapter/processor_vla_adapter.py`
- `factory_patch_snippet.diff`
- `train_patch_snippet.diff`

## 当前这个最小版已经实现了什么
- 新 policy 类型: `vla_adapter`
- 新 config 类型: `VLAAdapterConfig`
- trainer 可调用的标准接口:
  - `forward`
  - `predict_action_chunk`
  - `select_action`
  - `reset`
  - `get_optim_params`
- 一个最小 action-prior + residual head 结构
- 可选 action-head checkpoint 初始化
- 可选 ratio-based trunk/expert 梯度裁剪 hook

## 它还没有忠实复现你现在的 VLA-Adapter 方法
目前这个最小版：
- 没有接入你当前真正的 VLM backbone
- 没有输出多层 hidden states
- 没有接你原来的 proprio projector / planner / FILM
- 训练 loss 先用的是最简单的 chunk L1
- `load_action_head_init()` 只做了最小 key 清洗，需要你按真实 ckpt 再补

## 推荐接入顺序
1. 先把这套文件拷到仓库里
2. 按两个 patch 修改 `factory.py` 和 `lerobot_train.py`
3. 用 `--policy.type=vla_adapter` 跑通训练
4. 再把 `MinimalVLAAdapterCore` 替换成你真实的 VLM + action head

## 参考训练命令
```bash
lerobot-train \
  --dataset.repo_id=/path/to/your/lerobot_dataset \
  --policy.type=vla_adapter \
  --output_dir=/path/to/output \
  --policy.device=cuda \
  --batch_size=16 \
  --steps=10000 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=8 \
  --policy.state_dim=8 \
  --policy.action_dim=7 \
  --policy.hidden_dim=512 \
  --policy.use_action_head_init=true \
  --policy.action_head_ckpt=/path/to/action_head--final_checkpoint.pt \
  --policy.use_ratio_grad_clip=true
```
