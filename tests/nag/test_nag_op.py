from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightx2v.common.ops.guidance.nag import apply_normalized_attention_guidance


def _attention_outputs(dtype=torch.float32):
    positive = torch.tensor([[1, -1, 2, -2], [1, 3, -2, -4]], dtype=dtype)
    negative = torch.tensor([[-8, 2, 3, -3], [3, 5, -3, -3]], dtype=dtype)
    return positive, negative


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nag_clips_l1_norm_per_row_over_merged_channels(dtype):
    positive, negative = _attention_outputs(dtype)

    actual = apply_normalized_attention_guidance(positive, negative, nag_scale=2, nag_tau=2, nag_alpha=0.25)

    # 2P - N is [10, -4, 1, -1] in the first row. Its L1 norm of 16
    # is clipped to 2 * 6 = 12 before blending with P.
    # The second row's 2P - N is [-1, 1, -1, -5]. Its norm of 8 stays below 2 * 10.
    expected = torch.tensor([[2.625, -1.5, 1.6875, -1.6875], [0.5, 2.5, -1.75, -4.25]], dtype=dtype)
    torch.testing.assert_close(actual, expected)


def test_nag_clips_before_float16_intermediate_can_overflow():
    positive = torch.tensor([[60000.0, -60000.0]], dtype=torch.float16)
    negative = -positive

    # The guided values reach ±540000 before clipping back to the positive norm.
    actual = apply_normalized_attention_guidance(positive, negative, nag_scale=5, nag_tau=1, nag_alpha=1)

    torch.testing.assert_close(actual, positive, rtol=0, atol=0)


@pytest.mark.parametrize("scale, alpha", [(1, 0.25), (2, 0)])
@pytest.mark.parametrize("inplace", [False, True])
def test_nag_identity_returns_positive_untouched(scale, alpha, inplace):
    positive, negative = _attention_outputs()
    original_positive = positive.clone()
    original_negative = negative.clone()

    actual = apply_normalized_attention_guidance(positive, negative, nag_scale=scale, nag_tau=0.5, nag_alpha=alpha, inplace=inplace)

    assert actual is positive
    torch.testing.assert_close(positive, original_positive, rtol=0, atol=0)
    torch.testing.assert_close(negative, original_negative, rtol=0, atol=0)


def test_nag_zero_norm_rows_stay_finite():
    positive = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, -2.0]])
    negative = torch.tensor([[0.0, 0.0], [-1.0, 2.0], [2.0, -4.0]])

    actual = apply_normalized_attention_guidance(positive, negative, nag_scale=2, nag_tau=2, nag_alpha=0.25)

    assert torch.isfinite(actual).all()
    expected = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.75, -1.5]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nag_inplace_reuses_only_negative_output(dtype):
    positive, negative = _attention_outputs(dtype)
    original_positive = positive.clone()
    original_negative = negative.clone()

    expected = apply_normalized_attention_guidance(positive, negative, nag_scale=2, nag_tau=2, nag_alpha=0.25)
    torch.testing.assert_close(positive, original_positive, rtol=0, atol=0)
    torch.testing.assert_close(negative, original_negative, rtol=0, atol=0)

    actual = apply_normalized_attention_guidance(positive, negative, nag_scale=2, nag_tau=2, nag_alpha=0.25, inplace=True)
    assert actual is negative
    torch.testing.assert_close(positive, original_positive, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _gloo_worker(rank, rendezvous, expected):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        positive, negative = _attention_outputs()
        positive_shard = positive.chunk(2, dim=-1)[rank].contiguous()
        negative_shard = negative.chunk(2, dim=-1)[rank].contiguous()
        for inplace in (False, True):
            actual = apply_normalized_attention_guidance(positive_shard, negative_shard, nag_scale=2, nag_tau=2, nag_alpha=0.25, tp_group=dist.group.WORLD, inplace=inplace)
            gathered = [torch.empty_like(actual) for _ in range(2)]
            dist.all_gather(gathered, actual)
            torch.testing.assert_close(torch.cat(gathered, dim=-1), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="PyTorch Gloo backend is unavailable")
def test_nag_tensor_parallel_matches_full_channel_result(tmp_path):
    positive, negative = _attention_outputs()
    # The first row's local ratios are 14 / 2 and 2 / 4. Both ranks need the
    # full-channel ratio of 16 / 6 to produce the same clipped row.
    expected = apply_normalized_attention_guidance(positive, negative, nag_scale=2, nag_tau=2, nag_alpha=0.25)

    mp.spawn(_gloo_worker, args=((tmp_path / "gloo").as_uri(), expected), nprocs=2, join=True)
