from types import SimpleNamespace

import torch
from torch import nn

from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from lerobot.policies.vla_adapter.modeling_vla_adapter import PI05ResidualCore
from lerobot.processor.core import TransitionKey
from lerobot.utils.constants import OBS_STATE


class DummyPI05(nn.Module):
    def __init__(self, chunk_size: int, max_action_dim: int, hidden_size: int):
        super().__init__()
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size
        self.config = SimpleNamespace(max_action_dim=max_action_dim)
        text_config = SimpleNamespace(hidden_size=hidden_size)
        paligemma_config = SimpleNamespace(text_config=text_config)
        paligemma = SimpleNamespace(config=paligemma_config)
        self.model = SimpleNamespace(
            paligemma_with_expert=SimpleNamespace(paligemma=paligemma)
        )
        self.last_noise = None

    def predict_action_chunk_with_context(self, batch, noise=None):
        batch_size = batch[OBS_STATE].shape[0]
        self.last_noise = None if noise is None else noise.detach().clone()
        actions = torch.zeros(
            batch_size,
            self.chunk_size,
            self.config.max_action_dim,
            device=batch[OBS_STATE].device,
        )
        context = torch.ones(batch_size, self.hidden_size, device=batch[OBS_STATE].device)
        return actions, context


def make_config(**overrides):
    return VLAAdapterConfig(
        state_dim=2,
        action_dim=3,
        hidden_dim=16,
        chunk_size=4,
        n_action_steps=4,
        pi05_context_dim=8,
        device="cpu",
        base_pretrained_path="unused-in-core-test",
        **overrides,
    )


def test_fixed_prior_noise_is_reused():
    config = make_config(prior_noise_mode="fixed", prior_noise_seed=7)
    pi05 = DummyPI05(config.chunk_size, max_action_dim=5, hidden_size=12)
    core = PI05ResidualCore(config, pi05)
    batch = {OBS_STATE: torch.zeros(2, config.state_dim)}

    core(batch)
    first_noise = pi05.last_noise
    core(batch)
    second_noise = pi05.last_noise

    assert first_noise.shape == (2, config.chunk_size, pi05.config.max_action_dim)
    torch.testing.assert_close(first_noise, second_noise)


def test_state_changes_residual_prediction():
    torch.manual_seed(0)
    config = make_config()
    pi05 = DummyPI05(config.chunk_size, max_action_dim=3, hidden_size=12)
    core = PI05ResidualCore(config, pi05).eval()

    zero_state_pred, _ = core({OBS_STATE: torch.zeros(1, config.state_dim)})
    one_state_pred, _ = core({OBS_STATE: torch.ones(1, config.state_dim)})

    assert not torch.allclose(zero_state_pred, one_state_pred)


def test_pi05_prompt_contains_normalized_state():
    step = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=2)
    transition = {
        TransitionKey.OBSERVATION: {OBS_STATE: torch.tensor([[0.0, 1.0]])},
        TransitionKey.COMPLEMENTARY_DATA: {"task": ["pick_up\nobject"]},
    }

    result = step(transition)
    prompt = result[TransitionKey.COMPLEMENTARY_DATA]["task"][0]

    assert prompt.startswith("Task: pick up object, State: ")
    assert prompt.endswith(";\nAction: ")
    assert "128 255" in prompt


def test_vla_adapter_is_limited_to_3000_steps():
    config = make_config()
    assert config.max_train_steps == 3_000
    assert config.scheduler_decay_steps == 3_000
