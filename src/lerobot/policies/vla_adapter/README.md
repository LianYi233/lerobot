# VLA Adapter with a frozen PI0.5 prior

This policy is a short residual-calibration stage on top of a frozen PI0.5 checkpoint. It is intentionally
limited to **3,000 optimizer steps**. Use the standard trainer; `lerobot_train_with_gc.py` is not required.

The PI0.5 checkpoint should preferably be fine-tuned on the same robot/action convention and quantile
statistics as the adapter dataset. The adapter calibrates the prior coordinates, consumes normalized robot
state directly, and uses PI0.5's contextualized vision-language prefix representation.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4 \
accelerate launch --multi_gpu --num_processes=2 --mixed_precision=bf16 \
src/lerobot/scripts/lerobot_train.py \
  --dataset.repo_id=libero \
  --dataset.root=/data2/wyn/datasets/libero/ \
  --dataset.video_backend=pyav \
  --dataset.use_imagenet_stats=false \
  --policy.type=vla_adapter \
  --policy.base_pretrained_path=/path/to/pi05_libero_checkpoint \
  --policy.freeze_backbone=true \
  --policy.use_pi05_prior=true \
  --policy.prior_noise_mode=fixed \
  --policy.residual_scale=0.1 \
  --policy.residual_l1_weight=0.001 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=8 \
  --policy.state_dim=8 \
  --policy.action_dim=7 \
  --policy.hidden_dim=512 \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=3000 \
  --save_freq=1000 \
  --output_dir=/path/to/output \
  --policy.push_to_hub=false \
  --wandb.enable=true
```

The trainer rejects VLA Adapter runs longer than 3,000 steps. Checkpoints are saved at steps 1,000, 2,000,
and 3,000 with the command above. Adapter checkpoints contain the trainable projections, fusion block, prior
calibration, and residual head; the frozen PI0.5 weights are referenced by `base_pretrained_path`.

The default LIBERO camera mapping is:

- `observation.images.image` -> `observation.images.base_0_rgb`
- `observation.images.image2` -> `observation.images.left_wrist_0_rgb`

Override `policy.pi05_image_key_mapping` when dataset camera keys differ.
