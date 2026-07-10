#!/usr/bin/env python
import logging
from collections import deque
from pathlib import Path
from typing import TypedDict, Unpack

import torch
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from lerobot.utils.constants import ACTION
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


class ActionSelectKwargs(TypedDict, total=False):
    noise: Tensor | None



class ResidualActionHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        chunk_size: int,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim

        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, chunk_size * action_dim),
        )

    def forward(self, context: Tensor) -> Tensor:
        out = self.net(context)
        return out.view(
            context.shape[0],
            self.chunk_size,
            self.action_dim,
        )


class PI05ResidualCore(nn.Module):
    def __init__(
        self,
        config: VLAAdapterConfig,
        pi05_policy: nn.Module,
    ):
        super().__init__()
        self.config = config
        self.pi05 = pi05_policy

        # 当前 smoke-test 版本使用 PI05 prior action chunk 作为 residual context。
        # 输入维度固定为 chunk_size * action_dim，因此不能使用 LazyLinear。
        self.context_proj = nn.Linear(
            config.chunk_size * config.action_dim,
            config.hidden_dim,
        )

        self.residual_head = ResidualActionHead(
            hidden_dim=config.hidden_dim,
            action_dim=config.action_dim,
            chunk_size=config.chunk_size,
        )

    def load_action_head_init(
        self,
        ckpt_path: str,
        strict: bool = False,
    ):
        if not ckpt_path:
            return

        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"action_head_ckpt not found: {ckpt_path}"
            )

        if ckpt_path.suffix == ".safetensors":
            state = load_file(str(ckpt_path))
        else:
            state = torch.load(
                str(ckpt_path),
                map_location="cpu",
            )

        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        if not isinstance(state, dict):
            raise TypeError(
                f"Unsupported action-head checkpoint type: {type(state)}"
            )

        target_state = self.state_dict()
        cleaned = {}
        skipped = []

        for key, value in state.items():
            if not torch.is_tensor(value):
                continue

            normalized = key

            for prefix in (
                "module.",
                "policy.",
            ):
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix):]

            candidates = []

            if normalized.startswith("residual_head."):
                candidates.append(normalized)

            elif normalized.startswith("model."):
                suffix = normalized[len("model."):]
                candidates.extend(
                    [
                        "residual_head.net." + suffix,
                        "residual_head." + suffix,
                    ]
                )

            elif normalized.startswith("net."):
                candidates.append(
                    "residual_head." + normalized
                )

            else:
                candidates.append(
                    "residual_head.net." + normalized
                )

            matched = False

            for candidate in candidates:
                if candidate not in target_state:
                    continue

                if target_state[candidate].shape != value.shape:
                    continue

                cleaned[candidate] = value
                matched = True
                break

            if not matched:
                skipped.append(key)

        incompatible = self.load_state_dict(
            cleaned,
            strict=False,
        )

        logging.info(
            "Loaded residual initialization from %s | "
            "loaded=%d skipped=%d missing=%d unexpected=%d",
            ckpt_path,
            len(cleaned),
            len(skipped),
            len(incompatible.missing_keys),
            len(incompatible.unexpected_keys),
        )

        if strict and skipped:
            raise RuntimeError(
                "Strict action-head loading failed: "
                f"{len(skipped)} tensors were incompatible."
            )

    def _prepare_pi05_batch(
        self,
        batch: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """
        Map LIBERO/LeRobot camera keys to the camera keys expected by
        the pretrained PI05 configuration.

        LIBERO:
          observation.images.image   -> third-person/base camera
          observation.images.image2  -> wrist/eye-in-hand camera

        The missing right-wrist camera will be padded and masked by PI05.
        """
        pi05_batch = dict(batch)

        image_aliases = {
            "observation.images.base_0_rgb": "observation.images.image",
            "observation.images.left_wrist_0_rgb": "observation.images.image2",
        }

        for pi05_key, dataset_key in image_aliases.items():
            if pi05_key not in pi05_batch and dataset_key in batch:
                pi05_batch[pi05_key] = batch[dataset_key]

        return pi05_batch

    def forward(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, dict]:
        pi05_batch = self._prepare_pi05_batch(batch)

        freeze_backbone = bool(
            getattr(self.config, "freeze_backbone", True)
        )

        if freeze_backbone:
            with torch.no_grad():
                prior_actions = self.pi05.predict_action_chunk(
                    pi05_batch
                )
        else:
            prior_actions = self.pi05.predict_action_chunk(
                pi05_batch
            )

        # Match the current VLAAdapter action horizon and action dimension.
        prior_actions = prior_actions[
            :,
            : self.config.chunk_size,
            : self.config.action_dim,
        ]

        # Current smoke-test adapter uses the PI05 action prior itself
        # as a compact context representation.
        context = prior_actions.flatten(1)
        context = context.to(
            device=self.context_proj.weight.device,
            dtype=self.context_proj.weight.dtype,
        )
        context = self.context_proj(context)

        residual_scale = float(
            getattr(self.config, "residual_scale", 1.0)
        )
        delta_actions = (
            self.residual_head(context) * residual_scale
        )

        prior_actions = prior_actions.to(
            device=delta_actions.device,
            dtype=delta_actions.dtype,
        )

        if bool(getattr(self.config, "use_pi05_prior", True)):
            pred_actions = prior_actions + delta_actions
        else:
            pred_actions = delta_actions

        aux = {
            "prior_actions": prior_actions,
            "delta_actions": delta_actions,
            "context_norm": (
                context.norm(dim=-1).mean().detach().item()
            ),
        }

        return pred_actions, aux


class VLAAdapterPolicy(PreTrainedPolicy):
    config_class = VLAAdapterConfig
    name = "vla_adapter"

    def __init__(self, config: VLAAdapterConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        if not getattr(config, "base_pretrained_path", None):
            raise ValueError(
                "Scheme A requires config.base_pretrained_path to point to a PI05 checkpoint."
            )

        pi05_policy = PI05Policy.from_pretrained(
            pretrained_name_or_path=config.base_pretrained_path
        )

        if bool(getattr(config, "freeze_backbone", True)):
            for p in pi05_policy.parameters():
                p.requires_grad = False
            pi05_policy.eval()

        self.model = PI05ResidualCore(
            config=config,
            pi05_policy=pi05_policy,
        )

        if bool(getattr(config, "use_action_head_init", False)) and getattr(config, "action_head_ckpt", None):
            self.model.load_action_head_init(
                config.action_head_ckpt,
                strict=bool(getattr(config, "strict_action_head_load", False)),
            )

        self.to(config.device)
        self.reset()

    def _save_pretrained(self, save_directory):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        self.config._save_pretrained(save_directory)

        model_to_save = self.module if hasattr(self, "module") else self
        state_dict = model_to_save.state_dict()

        adapter_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model.context_proj.") or k.startswith("model.residual_head."):
                if torch.is_tensor(v):
                    adapter_state_dict[k] = v.detach().clone().contiguous().cpu()
                else:
                    adapter_state_dict[k] = v

        save_file(adapter_state_dict, str(save_directory / SAFETENSORS_SINGLE_FILE))

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config=None,
        strict: bool = False,
        **kwargs,
    ):
        if config is None:
            raise ValueError("VLAAdapterPolicy.from_pretrained requires config.")

        policy = cls(config=config, **kwargs)

        model_file = Path(pretrained_name_or_path) / SAFETENSORS_SINGLE_FILE
        if not model_file.exists():
            raise FileNotFoundError(f"Cannot find safetensors file: {model_file}")

        state_dict = load_file(str(model_file))
        missing_keys, unexpected_keys = policy.load_state_dict(state_dict, strict=strict)

        logging.info(
            "[VLAAdapter] loaded adapter weights from %s | missing=%d unexpected=%d",
            pretrained_name_or_path,
            len(missing_keys),
            len(unexpected_keys),
        )
        return policy

    def get_optim_params(self):
        if bool(getattr(self.config, "freeze_backbone", True)):
            return (
                list(self.model.context_proj.parameters())
                + list(self.model.residual_head.parameters())
            )

        return (
            list(self.model.pi05.parameters())
            + list(self.model.context_proj.parameters())
            + list(self.model.residual_head.parameters())
        )

    def reset(self):
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def _prepare_target(self, batch: dict[str, Tensor], pred: Tensor) -> Tensor:
        target = batch[ACTION].to(pred.device, dtype=pred.dtype)
        if target.ndim == 2:
            target = target.unsqueeze(1)
        if target.shape[1] < pred.shape[1]:
            pad_steps = pred.shape[1] - target.shape[1]
            pad = target[:, -1:].expand(target.shape[0], pad_steps, target.shape[-1])
            target = torch.cat([target, pad], dim=1)
        target = target[:, : pred.shape[1], : pred.shape[2]]
        return target

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean"):
        pred, aux = self.model(batch)
        target = self._prepare_target(batch, pred)

        abs_err = (pred - target).abs()
        per_sample_loss = abs_err.mean(dim=(1, 2))

        prior_l1 = (aux["prior_actions"] - target).abs().mean().detach().item()
        delta_l1 = aux["delta_actions"].abs().mean().detach().item()

        output_dict = {
            "loss_l1": per_sample_loss.mean().detach().item(),
            "prior_l1": prior_l1,
            "delta_l1": delta_l1,
            "context_norm": aux["context_norm"],
        }

        if reduction == "none":
            return per_sample_loss, output_dict
        return per_sample_loss.mean(), output_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()
        pred, _ = self.model(batch)
        return pred

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def clip_gradients(self, accelerator=None) -> dict:
        adapter_params = (
            list(self.model.context_proj.parameters())
            + list(self.model.residual_head.parameters())
        )

        def grad_norm(params) -> Tensor:
            grads = [p.grad.detach() for p in params if p.grad is not None]
            if not grads:
                return torch.tensor(0.0, device=next(self.parameters()).device)
            return torch.norm(torch.stack([g.norm(2) for g in grads]), 2)

        adapter_norm = grad_norm(adapter_params)

        threshold = torch.tensor(
            float(getattr(self.config, "optimizer_grad_clip_norm", 10.0)),
            device=adapter_norm.device,
        )
        torch.nn.utils.clip_grad_norm_(adapter_params, threshold.item())

        return {
            "adapter_grad_norm": float(adapter_norm.item()),
            "adapter_clip_threshold": float(threshold.item()),
        }