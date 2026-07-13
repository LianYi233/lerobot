
#!/usr/bin/env python
import builtins
import logging
from collections import deque
from pathlib import Path
from typing import TypedDict, Unpack

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from lerobot.configs.types import FeatureType
from lerobot.policies.pretrained import PreTrainedPolicy, T
from lerobot.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)


class ActionSelectKwargs(TypedDict, total=False):
    noise: Tensor | None


def masked_mean(x: Tensor, mask: Tensor | None, dim: int = 1) -> Tensor:
    if mask is None:
        return x.mean(dim=dim)
    mask = mask.to(x.dtype)
    denom = mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (x * mask.unsqueeze(-1)).sum(dim=dim) / denom.squeeze(dim)


class TinyVisualEncoder(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, image: Tensor) -> Tensor:
        feat = self.net(image).flatten(1)
        return self.proj(feat)


class ActionPriorGRU(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int, chunk_size: int, num_layers: int):
        super().__init__()
        self.default_queries = nn.Parameter(torch.randn(chunk_size, hidden_dim) * 0.02)
        self.in_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, action_dim)

    def forward(self, context: Tensor) -> Tensor:
        bsz = context.shape[0]
        seed = self.default_queries.unsqueeze(0).expand(bsz, -1, -1)
        seed = seed + self.in_proj(context).unsqueeze(1)
        out, _ = self.gru(seed)
        return self.out_proj(out)


class ResidualActionHead(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int, chunk_size: int):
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
        return out.view(context.shape[0], self.chunk_size, self.action_dim)


class MinimalVLAAdapterCore(nn.Module):
    def __init__(self, config: VLAAdapterConfig):
        super().__init__()
        self.config = config

        self.text_emb = nn.Embedding(config.text_vocab_size, config.hidden_dim)
        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)
        self.visual_encoder = TinyVisualEncoder(config.hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_dim * 3, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )

        self.action_prior = ActionPriorGRU(
            hidden_dim=config.hidden_dim,
            action_dim=config.action_dim,
            chunk_size=config.chunk_size,
            num_layers=config.action_prior_num_layers,
        )
        self.residual_head = ResidualActionHead(
            hidden_dim=config.hidden_dim,
            action_dim=config.action_dim,
            chunk_size=config.chunk_size,
        )

    def _get_visual_keys(self, batch: dict[str, Tensor]) -> list[str]:
        keys = []
        for key, feat in self.config.input_features.items():
            if feat.type == FeatureType.VISUAL and key in batch:
                keys.append(key)
        return keys

    def encode(self, batch: dict[str, Tensor]) -> Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        state = batch[OBS_STATE].to(device=device, dtype=dtype)
        state_feat = self.state_proj(state)

        token_ids = batch[OBS_LANGUAGE_TOKENS].to(device=device)
        text_feat = self.text_emb(token_ids)
        attn_mask = batch.get(OBS_LANGUAGE_ATTENTION_MASK)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=device)
        text_feat = masked_mean(text_feat, attn_mask)

        visual_keys = self._get_visual_keys(batch)
        if len(visual_keys) == 0:
            visual_feat = torch.zeros_like(state_feat)
        else:
            image_feats = []
            for key in visual_keys:
                img = batch[key].to(device=device, dtype=torch.float32)
                if img.dim() == 5:
                    img = img[:, -1]
                image_feats.append(self.visual_encoder(img).to(dtype))
            visual_feat = torch.stack(image_feats, dim=0).mean(dim=0)

        fused = torch.cat([state_feat, text_feat.to(dtype), visual_feat], dim=-1)
        return self.fusion(fused)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        context = self.encode(batch)
        prior_actions = self.action_prior(context)
        delta_actions = self.residual_head(context)
        pred_actions = prior_actions + delta_actions
        aux = {
            "prior_actions": prior_actions,
            "delta_actions": delta_actions,
            "context_norm": context.norm(dim=-1).mean().detach().item(),
        }
        return pred_actions, aux

    def load_action_head_init(self, ckpt_path: str, strict: bool = False):
        if ckpt_path is None:
            return
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"action_head_ckpt not found: {ckpt_path}")

        if path.suffix == ".safetensors":
            state = load_file(str(path))
        else:
            state = torch.load(str(path), map_location="cpu")

        if "state_dict" in state:
            state = state["state_dict"]

        cleaned = {}
        for k, v in state.items():
            nk = k
            if nk.startswith("module."):
                nk = nk[len("module."):]
            if nk.startswith("action_prior."):
                cleaned[nk] = v
            elif nk.startswith("model."):
                cleaned["residual_head." + nk[len("model."):]] = v
            elif nk.startswith("residual_head."):
                cleaned[nk] = v

        missing, unexpected = self.load_state_dict(cleaned, strict=strict)
        logging.info(
            "Loaded action head init from %s | missing=%d unexpected=%d",
            ckpt_path,
            len(missing),
            len(unexpected),
        )


class VLAAdapterPolicy(PreTrainedPolicy):
    config_class = VLAAdapterConfig
    name = "vla_adapter"

    def __init__(self, config: VLAAdapterConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = MinimalVLAAdapterCore(config)

        if config.use_action_head_init and config.action_head_ckpt:
            self.model.load_action_head_init(
                config.action_head_ckpt,
                strict=config.strict_action_head_load,
            )

        self.to(config.device)
        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        config=None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,
        **kwargs,
    ) -> T:
        return super().from_pretrained(
            pretrained_name_or_path=pretrained_name_or_path,
            config=config,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )

    def get_optim_params(self):
        return self.parameters()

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
        delta_l1 = (aux["delta_actions"]).abs().mean().detach().item()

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
        trunk_params = (
            list(self.model.text_emb.parameters())
            + list(self.model.state_proj.parameters())
            + list(self.model.visual_encoder.parameters())
            + list(self.model.fusion.parameters())
        )
        expert_params = list(self.model.action_prior.parameters()) + list(self.model.residual_head.parameters())

        def grad_norm(params) -> Tensor:
            grads = [p.grad.detach() for p in params if p.grad is not None]
            if not grads:
                return torch.tensor(0.0, device=next(self.parameters()).device)
            return torch.norm(torch.stack([g.norm(2) for g in grads]), 2)

        trunk_norm = grad_norm(trunk_params)
        expert_norm = grad_norm(expert_params)

        if self.config.use_ratio_grad_clip and trunk_norm.item() > 0:
            n_trunk = sum(p.numel() for p in trunk_params if p.requires_grad)
            n_expert = sum(p.numel() for p in expert_params if p.requires_grad)
            threshold = trunk_norm * (float(n_expert) / max(float(n_trunk), 1.0))
            threshold = threshold * self.config.action_expert_grad_scale
            threshold = threshold.clamp(
                min=self.config.min_clip_threshold,
                max=self.config.max_clip_threshold,
            )
            torch.nn.utils.clip_grad_norm_(expert_params, threshold.item())
        else:
            threshold = torch.tensor(float(self.config.optimizer_grad_clip_norm), device=trunk_norm.device)
            torch.nn.utils.clip_grad_norm_(expert_params, threshold.item())

        return {
            "trunk_grad_norm": float(trunk_norm.item()),
            "expert_grad_norm": float(expert_norm.item()),
            "expert_clip_threshold": float(threshold.item()),
        }
