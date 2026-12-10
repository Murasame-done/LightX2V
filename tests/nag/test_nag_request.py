import argparse

import pydantic
import pytest
import torch

from lightx2v.common.ops.guidance.nag_state import NAGConfig, NAGRequest, resolve_nag_request
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.runners.registry import get_model_spec
from lightx2v.server.schema import build_task_request
from lightx2v.utils.set_config import build_startup_config


@pytest.fixture
def runner(longcat_args):
    return BaseRunner(build_startup_config(longcat_args, configure_runtime=False))


def _input_info(runner, **fields):
    request = build_task_request(runner.config).model_validate(fields)
    return runner.prepare_request(request.model_dump(include=fields.keys(), exclude_unset=True))


def test_omitted_request_settings_enable_subtitle_nag(runner):
    info = _input_info(runner)

    assert resolve_nag_request(info) == NAGRequest("字幕", NAGConfig(5.0, 1.0, 0.15, 0.9), None)
    assert resolve_nag_request(_input_info(runner, enable_nag=None)) == resolve_nag_request(info)


def test_request_values_override_request_defaults(runner):
    info = _input_info(runner, nag_negative_prompt="  glasses, eyeglasses ", nag_tau=1.5)

    assert resolve_nag_request(info) == NAGRequest("glasses, eyeglasses", NAGConfig(5.0, 1.5, 0.15, 0.9), None)


def test_empty_prompt_is_a_real_negative(runner):
    assert resolve_nag_request(_input_info(runner, nag_negative_prompt="   ")).prompt == ""


def test_explicit_false_disables_nag(runner):
    info = _input_info(runner, enable_nag=False, nag_negative_prompt="subtitles")
    assert resolve_nag_request(info) is None

    info.nag_stats_path = "stats.json"
    with pytest.raises(ValueError, match="nag_stats_path requires enable_nag"):
        resolve_nag_request(info)


def test_cli_can_disable_nag(runner):
    config = runner.config
    spec = get_model_spec(config["model_cls"])
    parser = argparse.ArgumentParser()
    for name, argument in spec.get_cli_arguments(config, "s2v").items():
        argument.add_to(parser, name)

    assert resolve_nag_request(runner.prepare_request(vars(parser.parse_args(["--no-enable_nag"])))) is None


@pytest.mark.parametrize("override", [{"nag_scale": 1}, {"nag_alpha": 0}])
def test_identity_settings_skip_the_negative_branch(runner, override):
    info = _input_info(runner, **override)
    assert resolve_nag_request(info) is None

    info.nag_stats_path = "stats.json"
    with pytest.raises(ValueError, match="nag_scale > 1 and nag_alpha > 0"):
        resolve_nag_request(info)


@pytest.mark.parametrize(
    "request_fields",
    [
        {"enable_nag": "false"},
        {"nag_negative_prompt": 5},
        {"nag_scale": 0.5},
        {"nag_scale": float("inf")},
        {"nag_tau": -0.1},
        {"nag_tau": float("nan")},
        {"nag_alpha": 1.01},
        {"nag_sigma_end": float("inf")},
        {"nag_stats_path": "stats.json"},
    ],
)
def test_invalid_http_request_values_are_rejected(runner, request_fields):
    with pytest.raises(pydantic.ValidationError):
        _input_info(runner, **request_fields)


def test_active_steps_follow_sigma_end():
    config = NAGConfig(5.0, 1.5, 0.3, 0.5)

    assert config.active_steps(torch.tensor([1.0, 0.75, 0.5, 0.25])) == (True, True, True, False)
