
#!/usr/bin/env python
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE


@PreTrainedConfig.register_subclass("vla_adapter")
@dataclass
class VLAAdapterConfig(PreTrainedConfig):
    state_dim: int = 8
    action_dim: int = 7
    hidden_dim: int = 512
    image_resolution: tuple[int, int] = (224, 224)

    chunk_size: int = 8
    n_action_steps: int = 8

    tokenizer_name: str = "google/paligemma-3b-pt-224"
    tokenizer_max_length: int = 128
    text_vocab_size: int = 257_152

    action_prior_num_layers: int = 2
    action_prior_hidden_dim: int = 512

    use_action_head_init: bool = False
    action_head_ckpt: str | None = None
    strict_action_head_load: bool = False

    base_pretrained_path: str | None = None   # PI05 base 的路径
    freeze_backbone: bool = True              # 先冻结 PI05，比真机小数据更稳
    use_pi05_prior: bool = True               # 方案 A 的开关
    residual_scale: float = 1.0               # 可选，初期可设 0.5 更稳
    pi05_context_dim: int = 512

    optimizer_lr: float = 2.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-5
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 100_000
    scheduler_decay_lr: float = 2.0e-5

    use_ratio_grad_clip: bool = False
    action_expert_grad_scale: float = 1.0
    min_clip_threshold: float = 0.05
    max_clip_threshold: float = 5.0

    use_proprio: bool = True
    use_film: bool = False
    use_minivlm: bool = True
    use_l1_regression: bool = True
    use_path_planner: bool = False

    device: str | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

    def validate_features(self) -> None:
        if OBS_STATE not in self.input_features:
            self.input_features[OBS_STATE] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.state_dim,),
            )
        if ACTION not in self.output_features:
            self.output_features[ACTION] = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.action_dim,),
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None
