import json
from pathlib import Path

import pydantic
import pytest

from lightx2v.utils.set_config import build_startup_config


@pytest.fixture
def minimax_args(tmp_path):
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "config.json").write_text("{}", encoding="utf-8")
    return {"model_cls": "minimax_h3", "model_variant": "fl2av", "model_path": str(tmp_path), "task": "t2av"}


def test_longcat_nag_defaults(longcat_args):
    config = build_startup_config(longcat_args, configure_runtime=False)

    assert config["request_defaults"] == {
        "num_frames": 93,
        "enable_nag": True,
        "nag_negative_prompt": "字幕",
        "nag_scale": 5.0,
        "nag_tau": 1.0,
        "nag_alpha": 0.15,
        "nag_sigma_end": 0.9,
    }


def test_nag_hyperparameters_are_request_defaults(tmp_path, longcat_args):
    defaults = {"enable_nag": False, "nag_scale": 5, "nag_tau": 1.5, "nag_alpha": 0.3, "nag_sigma_end": 0.5, "nag_negative_prompt": "subtitles"}
    config_path = tmp_path / "startup.json"
    config_path.write_text(json.dumps({"request_defaults": defaults}), encoding="utf-8")

    config = build_startup_config(longcat_args | {"config_json": str(config_path)}, configure_runtime=False)

    assert {name: config["request_defaults"][name] for name in defaults} == defaults


@pytest.mark.parametrize("name", ["enable_nag", "nag_scale", "nag_tau", "nag_alpha", "nag_sigma_end"])
def test_top_level_nag_request_fields_are_rejected(longcat_args, name):
    with pytest.raises(ValueError, match=name):
        build_startup_config(longcat_args | {name: 1.0}, configure_runtime=False)


def test_enable_nag_requires_model_support(minimax_args):
    with pytest.raises(ValueError, match="does not support request_defaults fields: enable_nag"):
        build_startup_config(minimax_args | {"request_defaults": {"enable_nag": True}}, configure_runtime=False)


def test_nag_default_cannot_be_null(longcat_args):
    with pytest.raises(ValueError, match="request_defaults.nag_scale cannot be null"):
        build_startup_config(longcat_args | {"request_defaults": {"nag_scale": None}}, configure_runtime=False)


@pytest.mark.parametrize("filename", ["s2v_bf16.json", "s2v_bf16_sp4.json", "s2v_fp8_sp4.json"])
def test_shipped_nag_configs_pass_startup_validation(filename, longcat_args):
    path = Path(__file__).parents[2] / "configs" / "longcat_video_avatar" / "h800" / filename
    config = build_startup_config(longcat_args | {"config_json": str(path)}, configure_runtime=False)

    assert config["request_defaults"]["enable_nag"] is True
    assert config["request_defaults"]["nag_negative_prompt"] == "字幕"


@pytest.mark.parametrize(("name", "value"), [("enable_nag", "false"), ("nag_scale", 0.5), ("nag_tau", -0.1), ("nag_alpha", 1.01), ("nag_sigma_end", -0.1)])
def test_invalid_nag_request_defaults_are_rejected(tmp_path, longcat_args, name, value):
    config_path = tmp_path / "startup.json"
    config_path.write_text(json.dumps({"request_defaults": {name: value}}), encoding="utf-8")

    with pytest.raises(pydantic.ValidationError, match=name):
        build_startup_config(longcat_args | {"config_json": str(config_path)}, configure_runtime=False)
