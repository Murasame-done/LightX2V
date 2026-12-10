import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightx2v.common.ops.guidance.cross_attn_nag import run_cross_attn_with_nag
from lightx2v.common.ops.guidance.nag import apply_normalized_attention_guidance
from lightx2v.common.ops.guidance.nag_state import NAGConfig, NAGRequest, NAGRuntimeState
from lightx2v.common.ops.guidance.nag_stats import NAGStats

CONFIG = NAGConfig(scale=2, tau=2, alpha=0.25, sigma_end=0, inplace=False)


def _outputs():
    positive = torch.tensor([[1.0, -1.0, 2.0, -2.0], [1.0, 3.0, -2.0, -4.0], [0.0, 0.0, 0.0, 0.0]])
    negative = torch.tensor([[-8.0, 2.0, 3.0, -3.0], [3.0, 5.0, -3.0, -3.0], [1.0, 1.0, 1.0, 1.0]])
    return positive, negative


def _expected_block(positive, negative, config):
    # 逐 token 的直接实现，零范数的 positive 行不计入统计。
    rows = []
    for p, n in zip(positive, negative):
        p_norm = p.abs().sum()
        if p_norm == 0:
            continue
        guided = p + (config.scale - 1) * (p - n)
        ratio = guided.abs().sum() / p_norm
        output = apply_normalized_attention_guidance(p[None], n[None], config.scale, config.tau, config.alpha)[0]
        rows.append((ratio, float(ratio > config.tau), (p - n).abs().sum() / p_norm, (output - p).abs().sum() / p_norm))
    values = torch.tensor(rows, dtype=torch.float64)
    return dict(zip(("guided_ratio", "clipped_fraction", "difference_ratio", "deviation_ratio"), values.mean(dim=0).tolist()))


def _request(path, config=CONFIG):
    return NAGRequest("subtitles", config, str(path))


def test_stats_match_direct_per_token_metrics(tmp_path):
    positive, negative = _outputs()
    stats = NAGStats(_request(tmp_path / "stats.json"))

    stats.begin_step(0)
    stats.record(positive, negative, CONFIG)
    stats.record(positive[:2], positive[:2], CONFIG)
    stats.begin_step(3)
    stats.record(positive[1:], negative[1:], CONFIG)
    stats.record(positive, negative, CONFIG)
    stats.save()

    report = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert report["nag_negative_prompt"] == "subtitles"
    assert (report["nag_scale"], report["nag_tau"], report["nag_alpha"], report["nag_sigma_end"]) == (2, 2, 0.25, 0)
    assert [step["step"] for step in report["steps"]] == [0, 3]
    full = _expected_block(positive, negative, CONFIG)
    # 第一行 2P-N 的 L1 范数 16 超过 2*6，第二行的 8 未超过 2*10。
    assert full["clipped_fraction"] == 0.5
    same = {"guided_ratio": 1.0, "clipped_fraction": 0.0, "difference_ratio": 0.0, "deviation_ratio": 0.0}
    tail = _expected_block(positive[1:], negative[1:], CONFIG)
    for actual, expected in zip([*report["steps"][0]["blocks"], *report["steps"][1]["blocks"]], [full, same, tail, full]):
        assert actual == pytest.approx(expected)
    # 步均值按 token 数加权，两个 block 各有两个有效 token。
    assert report["steps"][0]["mean"] == pytest.approx({name: (full[name] + same[name]) / 2 for name in full})


@pytest.mark.parametrize("inplace", [False, True])
def test_cross_attention_records_before_inplace_guidance(tmp_path, inplace):
    positive, negative = _outputs()
    config = NAGConfig(scale=2, tau=2, alpha=0.25, sigma_end=0, inplace=inplace)
    stats = NAGStats(_request(tmp_path / "stats.json", config))
    stats.begin_step(0)

    def project_kv(context):
        return context, context

    def attend(q, k, v):
        # 注意力输出取 value 的新副本，满足原地 NAG 对 negative 输出可写且与 positive 不重叠的要求。
        return v.clone()

    output = run_cross_attn_with_nag(None, positive, NAGRuntimeState(config, negative, (True,), stats), project_kv, attend)

    torch.testing.assert_close(output, apply_normalized_attention_guidance(positive, negative, 2, 2, 0.25))
    stats.save()
    report = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert report["steps"][0]["blocks"][0] == pytest.approx(_expected_block(positive, negative, config))


def test_stats_reject_incomplete_records(tmp_path):
    positive, negative = _outputs()
    stats = NAGStats(_request(tmp_path / "stats.json"))
    with pytest.raises(RuntimeError, match="begin_step"):
        stats.record(positive, negative, CONFIG)
    with pytest.raises(RuntimeError, match="no denoising step"):
        stats.save()

    stats.begin_step(0)
    stats.record(positive, negative, CONFIG)
    stats.begin_step(1)
    with pytest.raises(RuntimeError, match="same nonzero block count"):
        stats.save()
    assert not (tmp_path / "stats.json").exists()


def _gloo_worker(rank, rendezvous, path, mode):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        positive, negative = _outputs()
        if mode == "tensor_parallel":
            # 两个 rank 持有同一批 token 的不同通道。
            stats = NAGStats(_request(path))
            stats.begin_step(0)
            shards = (positive.chunk(2, dim=-1)[rank].contiguous(), negative.chunk(2, dim=-1)[rank].contiguous())
            stats.record(*shards, CONFIG, tp_group=dist.group.WORLD)
        else:
            # 序列并行时两个 rank 持有不同 token，保存时在组内求和。
            stats = NAGStats(_request(path), group=dist.group.WORLD)
            stats.begin_step(0)
            rows = slice(0, 1) if rank == 0 else slice(1, 3)
            stats.record(positive[rows], negative[rows], CONFIG)
        stats.save()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="PyTorch Gloo backend is unavailable")
@pytest.mark.parametrize("mode", ["tensor_parallel", "sequence_parallel"])
def test_distributed_stats_match_single_process(tmp_path, mode):
    path = tmp_path / "stats.json"
    mp.spawn(_gloo_worker, args=((tmp_path / "gloo").as_uri(), str(path), mode), nprocs=2, join=True)

    report = json.loads(path.read_text(encoding="utf-8"))
    positive, negative = _outputs()
    assert report["steps"][0]["blocks"][0] == pytest.approx(_expected_block(positive, negative, CONFIG))
