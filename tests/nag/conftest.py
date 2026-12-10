import json

import pytest


@pytest.fixture
def longcat_args(tmp_path):
    model_path = tmp_path / "LongCat-Video-Avatar-1.6"
    configs = {
        model_path / "base_model" / "config.json": {
            "_class_name": "LongCatVideoAvatarTransformer3DModel",
            "audio_prenorm": False,
            "num_heads": 24,
        },
        model_path / "scheduler" / "scheduler_config.json": {"shift": 5},
        tmp_path / "LongCat-Video" / "vae" / "config.json": {"dim_mult": [1, 2, 4, 4], "latents_mean": [0.0], "latents_std": [1.0]},
    }
    for path, data in configs.items():
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return {"model_cls": "longcat_video_avatar", "model_path": str(model_path), "task": "s2v"}
