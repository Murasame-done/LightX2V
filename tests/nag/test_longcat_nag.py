from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightx2v.common.ops.guidance.nag_state import NAGConfig, NAGRequest, NAGRuntimeState
from lightx2v.common.ops.guidance.nag_stats import NAGStats
from lightx2v.models.networks.longcat_video_avatar.infer import AvatarTransformerInfer
from lightx2v.models.networks.longcat_video_avatar.model import LongCatVideoAvatarModel
from lightx2v.models.runners.longcat_video_avatar.request_spec import SPECS
from lightx2v.models.schedulers.longcat_video_avatar.scheduler import LongCatVideoAvatarScheduler


def test_longcat_exposes_nag_prompt_at_request_boundary():
    model = "longcat_video_avatar"
    task = "s2v"
    config = {"model_cls": model, "task": task}
    spec = SPECS[model]

    argument = spec.get_arguments(config, task)["nag_negative_prompt"]
    assert argument.type is str
    assert argument.constraints["strict"]
    assert argument.cli and argument.server
    assert "nag_negative_prompt" in spec.get_input_arguments(config, task)
    assert "negative_prompt" not in spec.get_fields(config, task)
    for name in ("enable_nag", "nag_scale", "nag_tau", "nag_alpha", "nag_sigma_end"):
        assert spec.get_arguments(config, task)[name].server
    stats = spec.get_arguments(config, task)["nag_stats_path"]
    assert stats.cli and not stats.server


@pytest.mark.parametrize("mode", ["disabled", "distinct_prompt", "identical_prompt"])
def test_longcat_text_nag_reuses_query_and_current_lora(mode):
    infer = AvatarTransformerInfer.__new__(AvatarTransformerInfer)
    infer.num_heads = 2
    tokens = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    positive = torch.full((3, 4), 2.0)
    negative = torch.ones_like(positive) if mode == "distinct_prompt" else positive.clone()
    config = NAGConfig(scale=2, tau=10, alpha=0.5, sigma_end=0, inplace=False)
    state = None if mode == "disabled" else NAGRuntimeState(config, negative, (True,))

    for strengths in ((1.0, 0.0), (0.0, 1.0)):
        infer.attention = SimpleNamespace(apply=Mock(side_effect=lambda q, k, v: q.flatten(1) + v.mean(0).flatten()))
        weights = SimpleNamespace(
            q=SimpleNamespace(apply=Mock(side_effect=lambda tokens, lora: tokens + lora[0])),
            kv=SimpleNamespace(apply=Mock(side_effect=lambda context, lora: torch.cat((-context, 2 * context + lora[1]), dim=-1))),
            q_norm=SimpleNamespace(apply=lambda q: q),
            k_norm=SimpleNamespace(apply=lambda k: k + 1),
            out=SimpleNamespace(apply=Mock(side_effect=lambda rows: 2 * rows)),
        )

        actual = infer._text_attn(tokens, positive, weights, strengths, nag_state=state)

        contexts = (positive,) if state is None else (positive, negative)
        assert weights.kv.apply.call_count == infer.attention.apply.call_count == len(contexts)
        weights.q.apply.assert_called_once_with(tokens, strengths)
        weights.out.apply.assert_called_once()
        q = infer.attention.apply.call_args_list[0].args[0]
        for context, projection, attended in zip(contexts, weights.kv.apply.call_args_list, infer.attention.apply.call_args_list):
            assert projection.args[0] is context
            assert projection.args[1] == strengths
            attended_q, k, v = attended.args
            assert attended_q is q
            torch.testing.assert_close(k, (1 - context).reshape(3, 2, 2))
            torch.testing.assert_close(v, (2 * context + strengths[1]).reshape(3, 2, 2))
        expected = 2 * (tokens + sum(strengths) + (5 if mode == "distinct_prompt" else 4))
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("cache_prefix", [False, True])
def test_longcat_nag_early_stop_keeps_request_state_and_prefix_cache(cache_prefix, tmp_path):
    scheduler = LongCatVideoAvatarScheduler({"infer_steps": 8, "sample_shift": 5.0, "mix_alpha": 1.0, "mix_steps": 4})
    scheduler.latents = torch.zeros(1, 1, 3, 1, 2)
    model = LongCatVideoAvatarModel.__new__(LongCatVideoAvatarModel)
    nag_config = NAGConfig(scale=2, tau=10, alpha=0.5, sigma_end=1, inplace=False)
    model.cache_condition_kv = cache_prefix
    model.weights = SimpleNamespace(blocks=(object(),), select_lora=lambda strengths: strengths)
    model.pre_infer = SimpleNamespace(infer=lambda latents, _: torch.zeros(latents.shape[2], 2, 4))
    model.transformer_infer = SimpleNamespace(infer=Mock(side_effect=lambda tokens, *_: tokens))
    model.post_infer = SimpleNamespace(infer=lambda tokens, *_: tokens)
    model.set_scheduler(scheduler)
    model.step_modulations = lambda *_: (None, None)
    # runner 按请求写入启用步，sigma_end=1 只保留第一步。
    active_steps = nag_config.active_steps(scheduler.sigmas[: scheduler.infer_steps])
    assert active_steps == (True,) + (False,) * 7
    stats = NAGStats(NAGRequest("glasses", nag_config, str(tmp_path / "stats.json")))
    state = NAGRuntimeState(nag_config, torch.ones(3, 4), active_steps, stats)
    rope = torch.zeros(3, 1, 2, 2)
    condition = {"nag_state": state, "num_cond_latents": 1, "rope": (rope, rope), "spatial_slices": (slice(None), slice(None))}

    scheduler.step_pre(0)
    model.infer(condition)
    active = model.transformer_infer.infer.call_args.args[2]
    assert active["nag_state"] is state
    assert active["num_cond_latents"] == 1
    cached = condition.get("condition_kv")
    assert (cached is not None) is cache_prefix

    scheduler.step_pre(1)
    model.infer(condition)
    tokens, _, stopped, _, _, layer_caches = model.transformer_infer.infer.call_args.args
    assert stopped["nag_state"] is None
    assert stopped["num_cond_latents"] == (0 if cache_prefix else 1)
    assert tokens.shape[0] == (2 if cache_prefix else 3)
    assert layer_caches is cached
    assert condition["nag_state"] is state
    assert condition["num_cond_latents"] == 1
    assert stats.steps == [0]


def test_longcat_nag_queries_exclude_prefix_and_audio_runs_once():
    infer = AvatarTransformerInfer.__new__(AvatarTransformerInfer)
    tokens = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    positive = torch.full((3, 4), 2.0)
    state = NAGRuntimeState(NAGConfig(scale=2, tau=10, alpha=0.5, sigma_end=0, inplace=False), torch.ones(3, 4), (True,))
    strengths = (1.0, 0.0)
    condition = {"num_cond_latents": 1, "text": positive, "nag_state": state}
    identity = SimpleNamespace(apply=lambda tensor, *_: tensor)
    weights = SimpleNamespace(
        self_attn=object(),
        text_attn=object(),
        audio_attn=object(),
        text_norm=identity,
        audio_norm=identity,
        ffn_gate=identity,
        ffn_up=identity,
        ffn_out=identity,
    )
    modulation = (torch.zeros(2, 24), torch.zeros(1, 12))
    infer._self_attn = Mock(return_value=(torch.zeros(6, 4), None))

    def text_attention(queries, text, weights, strengths, nag_state):
        assert nag_state is state
        assert text is positive
        torch.testing.assert_close(queries, tokens[1:].flatten(0, 1))
        return torch.full_like(queries, 3)

    infer._text_attn = Mock(side_effect=text_attention)
    infer._audio_attn = Mock(return_value=torch.zeros_like(tokens[1:]))

    output = infer.infer_block(weights, tokens, modulation, condition, strengths, layer_cache=None)

    infer._text_attn.assert_called_once()
    infer._audio_attn.assert_called_once()
    torch.testing.assert_close(infer._audio_attn.call_args.args[0], tokens[1:] + 3)
    torch.testing.assert_close(output[0], tokens[0])
    torch.testing.assert_close(output[1:], tokens[1:] + 3)
