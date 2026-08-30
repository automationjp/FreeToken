from __future__ import annotations

import pytest
import torch

from freetoken.core import Req, SamplingParams


def _req(*, output_len: int = 16) -> Req:
    return Req(
        input_ids=torch.tensor([10, 11, 12], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=output_len,
        uid=7,
        sampling_params=SamplingParams(),
        cache_handle=None,
    )


@pytest.mark.parametrize("accepted", [1, 4, 8])
def test_req_atomically_commits_accepted_tentative_prefix(accepted: int):
    req = _req()
    candidates = torch.arange(100, 108, dtype=torch.int32)
    base_ptr = req.input_ids.data_ptr()

    req.stage_tentative(candidates)

    assert req.committed_len == 3
    assert req.tentative_len == 11
    assert req.input_ids.tolist() == [10, 11, 12]
    assert req.tentative_input_ids.tolist() == [10, 11, 12, *range(100, 108)]

    committed = req.commit_tentative(accepted)

    assert committed.tolist() == list(range(100, 100 + accepted))
    assert req.committed_len == req.tentative_len == 3 + accepted
    assert req.input_ids.tolist() == [10, 11, 12, *range(100, 100 + accepted)]
    assert req.input_ids.data_ptr() == base_ptr
    assert req.cached_len == 3 + accepted
    assert req.device_len == 4 + accepted


def test_req_rejects_invalid_commit_without_changing_transaction():
    req = _req()
    req.stage_tentative(torch.arange(100, 108, dtype=torch.int32))
    before = req.tentative_input_ids.clone()

    with pytest.raises(ValueError, match="accepted"):
        req.commit_tentative(0)
    with pytest.raises(ValueError, match="accepted"):
        req.commit_tentative(9)

    assert req.committed_len == 3
    assert req.tentative_len == 11
    assert torch.equal(req.tentative_input_ids, before)


def test_req_abort_discards_tentative_tokens_and_allows_legacy_append():
    req = _req()
    req.stage_tentative(torch.arange(100, 108, dtype=torch.int32))

    req.abort_tentative()
    req.append_host(torch.tensor([77], dtype=torch.int32))

    assert req.committed_len == req.tentative_len == 4
    assert req.input_ids.tolist() == [10, 11, 12, 77]


def test_complete_one_and_append_host_keep_existing_single_token_behavior():
    req = _req(output_len=2)

    req.complete_one()
    assert (req.cached_len, req.device_len) == (3, 4)
    assert req.committed_len == req.tentative_len == 3

    req.append_host(torch.tensor([99], dtype=torch.int32))
    assert req.input_ids.tolist() == [10, 11, 12, 99]
    assert req.committed_len == req.tentative_len == 4


def test_req_rejects_nested_or_oversized_tentative_blocks():
    req = _req()
    with pytest.raises(ValueError, match="1..8"):
        req.stage_tentative(torch.arange(9, dtype=torch.int32))

    req.stage_tentative(torch.tensor([20], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="active"):
        req.stage_tentative(torch.tensor([21], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="active"):
        req.append_host(torch.tensor([21], dtype=torch.int32))
