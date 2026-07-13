#!/usr/bin/env python
import logging
from collections import deque
from pathlib import Path
from typing import TypedDict, Unpack

import torch
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from lerobot.utils.constants import ACTION, OBS_STATE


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

        pi05_hidden_dim = int(
            self.pi05.model.paligemma_with_expert.paligemma.config.text_config.hidden_size
        )

        # Preserve the action-prior pathway while also conditioning the residual
        # on robot state and contextualized PI0.5 vision-language prefix features.
        self.context_proj = nn.Linear(
            config.chunk_size * config.action_dim,
            config.hidden_dim,
        )
        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)
        self.pi05_context_proj = nn.Linear(pi05_hidden_dim, config.pi05_context_dim)
        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + config.pi05_context_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )

        # Learn an affine calibration between the PI0.5 checkpoint's normalized
        # action coordinates and the current dataset's normalized coordinates.
        self.prior_calibration = nn.Linear(config.action_dim, config.action_dim)
        nn.init.eye_(self.prior_calibration.weight)
        nn.init.zeros_(self.prior_calibration.bias)

        self.residual_head = ResidualActionHead(
            hidden_dim=config.hidden_dim,
            action_dim=config.action_dim,
            chunk_size=config.chunk_size,
        )

        noise_generator = torch.Generator(device="cpu")
        noise_generator.manual_seed(config.prior_noise_seed)
        fixed_prior_noise = torch.randn(
            1,
            config.chunk_size,
            self.pi05.config.max_action_dim,
            generator=noise_generator,
            dtype=torch.float32,
        )
        self.register_buffer("fixed_prior_noise", fixed_prior_noise, persistent=False)

    def adapter_parameters(self):
        modules = (
            self.context_proj,
            self.state_proj,
            self.pi05_context_proj,
            self.fusion,
            self.prior_calibration,
            self.residual_head,
        )
        for module in modules:
            yield from module.parameters()

    def _get_prior_noise(self, batch_size: int, device: torch.device) -> Tensor | None:
        if self.config.prior_noise_mode == "random":
            return None
        return self.fixed_prior_noise.to(device=device).expand(batch_size, -1, -1).clone()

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

        for pi05_key, dataset_key in self.config.pi05_image_key_mapping.items():
            if pi05_key not in pi05_batch and dataset_key in batch:
                pi05_batch[pi05_key] = batch[dataset_key]

        return pi05_batch

    def forward(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, dict]:
        pi05_batch = self._prepare_pi05_batch(batch)

        state = batch.get(OBS_STATE)
        if state is None:
            raise ValueError(f"VLAAdapter requires {OBS_STATE!r} in every batch")

        self.pi05.eval()
        prior_noise = self._get_prior_noise(state.shape[0], state.device)
        with torch.no_grad():
            prior_actions, pi05_context = self.pi05.predict_action_chunk_with_context(
                pi05_batch,
                noise=prior_noise,
            )

        # Match the current VLAAdapter action horizon and action dimension.
        raw_prior_actions = prior_actions[
            :,
            : self.config.chunk_size,
            : self.config.action_dim,
        ]
        expected_shape = (self.config.chunk_size, self.config.action_dim)
        if raw_prior_actions.shape[1:] != expected_shape:
            raise ValueError(
                f"PI05 prior shape {tuple(raw_prior_actions.shape[1:])} does not match "
                f"VLAAdapter shape {expected_shape}"
            )

        adapter_dtype = self.context_proj.weight.dtype
        adapter_device = self.context_proj.weight.device
        raw_prior_actions = raw_prior_actions.to(device=adapter_device, dtype=adapter_dtype)
        state = state.to(device=adapter_device, dtype=adapter_dtype)
        pi05_context = pi05_context.to(device=adapter_device, dtype=adapter_dtype)

        calibrated_prior_actions = self.prior_calibration(raw_prior_actions)

        prior_features = self.context_proj(calibrated_prior_actions.flatten(1))
        state_features = self.state_proj(state)
        pi05_features = self.pi05_context_proj(pi05_context)
        context = self.fusion(
            torch.cat([prior_features, state_features, pi05_features], dim=-1)
        )

        residual_scale = float(
            getattr(self.config, "residual_scale", 1.0)
        )
        delta_actions = (
            self.residual_head(context) * residual_scale
        )

        if bool(getattr(self.config, "use_pi05_prior", True)):
            pred_actions = calibrated_prior_actions + delta_actions
        else:
            pred_actions = delta_actions

        aux = {
            "raw_prior_actions": raw_prior_actions,
            "prior_actions": calibrated_prior_actions,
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

        actual_action_dim = config.output_features[ACTION].shape[0]
        if actual_action_dim != config.action_dim:
            raise ValueError(
                f"Dataset action dimension is {actual_action_dim}, but VLAAdapter action_dim is "
                f"{config.action_dim}. Set --policy.action_dim={actual_action_dim}."
            )
        actual_state_dim = config.input_features[OBS_STATE].shape[0]
        if actual_state_dim != config.state_dim:
            raise ValueError(
                f"Dataset state dimension is {actual_state_dim}, but VLAAdapter state_dim is "
                f"{config.state_dim}. Set --policy.state_dim={actual_state_dim}."
            )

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

        # The adapter only consumes `chunk_size` actions. PI0.5 supports a
        # dynamic action-token length, so avoid generating and discarding the
        # default 50-step horizon on every training iteration.
        pi05_policy.config.chunk_size = config.chunk_size
        pi05_policy.config.n_action_steps = config.chunk_size
        pi05_policy.model.config.chunk_size = config.chunk_size

        self.model = PI05ResidualCore(
            config=config,
            pi05_policy=pi05_policy,
        )

        if bool(getattr(config, "use_action_head_init", False)) and getattr(
            config, "action_head_ckpt", None
        ):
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

        adapter_prefixes = (
            "model.context_proj.",
            "model.state_proj.",
            "model.pi05_context_proj.",
            "model.fusion.",
            "model.prior_calibration.",
            "model.residual_head.",
        )
        adapter_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith(adapter_prefixes):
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
        return list(self.model.adapter_parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        # `super().train()` recurses into all children. Keep the frozen PI0.5
        # prior in evaluation mode while the adapter is trained.
        self.model.pi05.eval()
        return self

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
        action_loss = abs_err.mean(dim=(1, 2))
        residual_reg = aux["delta_actions"].abs().mean(dim=(1, 2))
        per_sample_loss = action_loss + self.config.residual_l1_weight * residual_reg

        raw_prior_l1 = (aux["raw_prior_actions"] - target).abs().mean().detach().item()
        prior_l1 = (aux["prior_actions"] - target).abs().mean().detach().item()
        delta_l1 = aux["delta_actions"].abs().mean().detach().item()

        output_dict = {
            "loss": per_sample_loss.mean().detach().item(),
            "loss_l1": action_loss.mean().detach().item(),
            "loss_residual_reg": residual_reg.mean().detach().item(),
            "raw_prior_l1": raw_prior_l1,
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
        adapter_params = list(self.model.adapter_parameters())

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
            "grad_norm": float(adapter_norm.item()),
            "adapter_grad_norm": float(adapter_norm.item()),
            "adapter_clip_threshold": float(threshold.item()),
        }
