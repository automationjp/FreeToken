from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch


def _fake_hf_config():
    return SimpleNamespace(
        to_dict=lambda: {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "dtype": "bfloat16",
            "text_config": {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5_text",
                "dtype": "bfloat16",
            },
        }
    )


def test_cli_dflash2_configuration_reaches_engine_and_scheduler(monkeypatch):
    """Integration RED: the public ft-serve parser must produce runtime config fields."""
    import freetoken.utils
    from freetoken.server.args import parse_args

    monkeypatch.setattr(freetoken.utils, "cached_load_hf_config", lambda _path: _fake_hf_config())

    config, run_shell = parse_args(
        [
            "--model",
            "target-model",
            "--speculative-algorithm",
            "dflash2",
            "--speculative-draft-model",
            "draft-model",
            "--speculative-draft-model-revision",
            "dedf8df68adfb1afeaf7b7480c0a0243108177b4",
            "--speculative-num-draft-tokens",
            "8",
            "--speculative-fallback-policy",
            "target_only",
            "--speculative-capacity-reserve",
            "16",
        ]
    )

    assert run_shell is False
    assert config.speculative_algorithm == "dflash2"
    assert config.speculative_draft_model_path == "draft-model"
    assert config.speculative_draft_model_revision == "dedf8df68adfb1afeaf7b7480c0a0243108177b4"
    assert config.speculative_num_draft_tokens == 8
    assert config.speculative_fallback_policy == "target_only"
    assert config.speculative_capacity_reserve == 16


def test_cli_target_only_defaults_do_not_require_or_enable_a_draft(monkeypatch):
    import freetoken.utils
    from freetoken.server.args import parse_args

    monkeypatch.setattr(freetoken.utils, "cached_load_hf_config", lambda _path: _fake_hf_config())

    config, _ = parse_args(["--model", "target-model"])

    assert config.speculative_algorithm == "none"
    assert config.speculative_draft_model_path is None
    assert config.speculative_draft_model_revision is None
    assert config.speculative_num_draft_tokens == 8
    assert config.dflash2_enabled is False


def test_dflash2_uses_target_tokenizer_when_draft_has_no_tokenizer(monkeypatch):
    import freetoken.utils
    from freetoken.engine.engine import _load_dflash2_target_tokenizer

    expected = object()
    observed = []
    monkeypatch.setattr(
        freetoken.utils,
        "load_tokenizer",
        lambda model_path: observed.append(model_path) or expected,
    )

    assert _load_dflash2_target_tokenizer("target-snapshot") is expected
    assert observed == ["target-snapshot"]


@pytest.mark.parametrize("block_size", ["1", "7", "9"])
def test_cli_rejects_non_checkpoint_dflash2_block_sizes(monkeypatch, block_size):
    import freetoken.utils
    from freetoken.server.args import parse_args

    monkeypatch.setattr(freetoken.utils, "cached_load_hf_config", lambda _path: _fake_hf_config())

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--model",
                "target-model",
                "--speculative-algorithm",
                "dflash2",
                "--speculative-draft-model",
                "draft-model",
                "--speculative-draft-model-revision",
                "revision",
                "--speculative-num-draft-tokens",
                block_size,
            ]
        )


def _target_logits(tokens: list[int], vocab_size: int = 256) -> torch.Tensor:
    logits = torch.full((1, len(tokens), vocab_size), -100.0)
    for position, token in enumerate(tokens):
        logits[0, position, token] = 100.0
    return logits


def test_block_size_eight_means_anchor_plus_seven_proposals_and_bonus():
    from freetoken.scheduler.dflash2_runtime import (
        DFLASH2_BLOCK_SIZE,
        DFLASH2_PROPOSAL_COUNT,
        resolve_verified_block,
    )

    proposals = torch.tensor([[10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    commit = resolve_verified_block(
        anchor_token_ids=torch.tensor([9], dtype=torch.int64),
        proposal_token_ids=proposals,
        target_logits=_target_logits([10, 11, 12, 13, 14, 15, 16, 77]),
        temperatures=torch.tensor([0.0]),
        request_seeds=torch.tensor([123], dtype=torch.int64),
        absolute_positions=torch.arange(8, dtype=torch.int64).view(1, 8),
    )[0]

    assert DFLASH2_BLOCK_SIZE == 8
    assert DFLASH2_PROPOSAL_COUNT == 7
    assert commit.accepted_proposals == 7
    assert commit.output_tokens.tolist() == [10, 11, 12, 13, 14, 15, 16, 77]
    assert commit.replay_input_tokens.tolist() == [9, 10, 11, 12, 13, 14, 15, 16]
    assert commit.replacement_or_bonus == 77


def test_partial_accept_keeps_replacement_separate_from_accepted_prefix():
    from freetoken.scheduler.dflash2_runtime import resolve_verified_block

    proposals = torch.tensor([[10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    commit = resolve_verified_block(
        anchor_token_ids=torch.tensor([9], dtype=torch.int64),
        proposal_token_ids=proposals,
        target_logits=_target_logits([10, 11, 99, 13, 14, 15, 16, 77]),
        temperatures=torch.tensor([0.0]),
        request_seeds=torch.tensor([123], dtype=torch.int64),
        absolute_positions=torch.arange(8, dtype=torch.int64).view(1, 8),
    )[0]

    assert commit.accepted_proposals == 2
    assert commit.output_tokens.tolist() == [10, 11, 99]
    assert commit.replay_input_tokens.tolist() == [9, 10, 11]
    assert commit.replacement_or_bonus == 99
    assert commit.state_tokens == 3


def test_explicit_context_resource_is_request_local_trimmed_and_abortable():
    from freetoken.scheduler.dflash2_runtime import DFlash2ContextStore

    store = DFlash2ContextStore(max_context_tokens=4)
    h1 = tuple(torch.arange(10, dtype=torch.float32).view(1, 5, 2) + i * 100 for i in range(5))
    h2 = tuple(torch.ones(1, 2, 2) * (i + 1) for i in range(5))
    store.append_committed(1, h1, torch.arange(5).view(1, 5))
    store.append_committed(2, h2, torch.arange(2).view(1, 2))

    c1 = store.get(1)
    c2 = store.get(2)
    assert c1.positions.tolist() == [[1, 2, 3, 4]]
    assert c2.positions.tolist() == [[0, 1]]
    assert not torch.equal(c1.hidden_states[0][:, -2:], c2.hidden_states[0])

    tentative = store.begin_tentative(1, expected_tokens=3)
    pending = tuple(torch.full((1, 3, 2), 900.0 + i) for i in range(5))
    tentative.stage(pending, torch.tensor([[5, 6, 7]]))
    tentative.commit_prefix(2)
    assert store.get(1).positions.tolist() == [[3, 4, 5, 6]]
    tentative.abort()
    assert store.get(1).positions.tolist() == [[1, 2, 3, 4]]

    store.release(1)
    assert store.has_context(1) is False
    assert store.has_context(2) is True


def test_dflash2_transaction_replays_target_inputs_but_publishes_replacement():
    from freetoken.core import Req, SamplingParams
    from freetoken.scheduler.cache import CacheManager
    from freetoken.scheduler.dflash2_runtime import DFlash2ContextStore
    from freetoken.scheduler.transaction import SpeculativeStateTransaction

    page_table = torch.full((2, 64), -1, dtype=torch.int32)
    cache = CacheManager(32, 1, page_table, "naive")
    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=7,
        sampling_params=SamplingParams(),
        cache_handle=None,
    )
    req.linear_slot_idx = 1

    class LinearPool:
        def begin_transaction(self, _slot):
            return SimpleNamespace(active=True)

        def resolve_transaction(self, transaction, *, accepted_tokens, verified_tokens):
            transaction.active = False
            return SimpleNamespace(
                replay_required=0 < accepted_tokens < verified_tokens
            )

        def abort_transaction(self, transaction):
            transaction.active = False

    linear_pool = LinearPool()
    store = DFlash2ContextStore(max_context_tokens=16)
    base = tuple(torch.zeros(1, 3, 2) for _ in range(5))
    store.append_committed(req.uid, base, torch.arange(3).view(1, 3))
    draft_resource = store.begin_tentative(req.uid, expected_tokens=8)
    draft_resource.stage(
        tuple(torch.ones(1, 8, 2) for _ in range(5)),
        torch.arange(3, 11).view(1, 8),
    )
    txn = SpeculativeStateTransaction.begin_dflash2(
        req=req,
        verify_token_count=8,
        target_cache=cache,
        linear_state_pool=linear_pool,
        draft_kv=draft_resource,
    )

    result = txn.resolve_dflash2(
        output_tokens=torch.tensor([10, 11, 99], dtype=torch.int32),
        replay_input_tokens=torch.tensor([9, 10, 11], dtype=torch.int32),
    )

    assert result.replay_required
    assert result.replay_tokens.tolist() == [9, 10, 11]
    assert result.publishable_tokens.numel() == 0
    assert req.input_ids.tolist() == [1, 2, 3, 9]
    assert store.get(req.uid).positions.tolist() == [[0, 1, 2, 3, 4, 5]]

    published = txn.commit_replay(replayed_tokens=3)
    assert published.publishable_tokens.tolist() == [10, 11, 99]
    assert req.input_ids.tolist() == [1, 2, 3, 9, 10, 11, 99]
    assert (req.cached_len, req.device_len, req.committed_len) == (6, 7, 7)


def test_stats_surface_aggregate_dflash2_metrics_without_tokens_or_prompts():
    from freetoken.message import UserReply
    from freetoken.server.stats import StatsTracker, build_stats

    metrics = {
        "draft_cycles": 2,
        "drafted_token_count": 14,
        "accepted_token_count": 9,
        "fallback_count": 1,
        "fallback_reasons": {"capacity_reserve": 1},
        "replay_count": 1,
    }
    tracker = StatsTracker()
    tracker.observe(
        UserReply(
            uid=1,
            incremental_output="",
            finished=False,
            dflash2_metrics=metrics,
        )
    )
    state = SimpleNamespace(
        stats=tracker,
        config=SimpleNamespace(
            served_model_name="model",
            max_seq_len=1024,
            page_size=1,
            speculative_algorithm="dflash2",
            model_config=SimpleNamespace(
                has_linear_attention=True,
                has_swa_attention=False,
                is_moe=True,
            ),
        ),
        ready_at=None,
        instance_id="instance",
    )

    payload = build_stats(state, p95_ms=0, ttft_mean_ms=0)

    assert payload["dflash2"] == metrics
    assert "token_ids" not in repr(payload["dflash2"])
    assert "prompt" not in repr(payload["dflash2"])


def test_scheduler_emits_every_committed_token_including_replacement():
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.scheduler.dflash2_runtime import DFlash2BatchForwardOutput
    from freetoken.scheduler.scheduler import Scheduler

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=42,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )
    req.stage_tentative(torch.tensor([10, 11, 99], dtype=torch.int32))
    req.commit_speculative(6)
    batch = Batch([req], "decode")

    class Event:
        def synchronize(self):
            pass

    @contextmanager
    def lazy_free_region():
        yield

    sent = []
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.cache_manager = SimpleNamespace(lazy_free_region=lazy_free_region)
    scheduler.decode_manager = SimpleNamespace(
        running_reqs=[req],
        remove_req=lambda _req: None,
    )
    scheduler.prefill_manager = SimpleNamespace(pending_list=[])
    scheduler.finished_reqs = set()
    scheduler.eos_token_ids = ()
    scheduler.toolcall_anchor_id = None
    scheduler.config = SimpleNamespace(page_size=1)
    scheduler.status_reporter = SimpleNamespace(
        report_batch=lambda *_args, **_kwargs: None
    )
    scheduler.dflash2_runtime = SimpleNamespace(
        metrics_snapshot=lambda: {"draft_cycles": 1}
    )
    scheduler._kv_usage_pages = lambda: (1, 8)
    scheduler._mamba_slot_usage = lambda: None
    scheduler._swa_token_usage = lambda: None
    scheduler._gpu_mem_bytes = lambda: 0
    scheduler.send_result = lambda reply: sent.extend(reply)

    output = DFlash2BatchForwardOutput(
        token_rows_cpu=(torch.tensor([10, 11, 99], dtype=torch.int32),),
        host_committed=(True,),
        copy_done_event=Event(),
    )
    Scheduler._process_last_data(
        scheduler,
        (SimpleNamespace(batch=batch), output),
    )

    assert [message.next_token for message in sent] == [10, 11, 99]
    assert [message.finished for message in sent] == [False, False, False]
    assert req.input_ids.tolist() == [1, 2, 3, 9, 10, 11, 99]


def test_runtime_capacity_fallback_is_target_only_and_transaction_free():
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.scheduler.dflash2_runtime import DFlash2EagerRuntime

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=17,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )

    class Event:
        def synchronize(self):
            pass

    runtime = DFlash2EagerRuntime(
        engine=SimpleNamespace(
            device=torch.device("cpu"),
            linear_state_pool=None,
        ),
        cache_manager=SimpleNamespace(available_size=0),
        token_pool=torch.zeros((1, 32), dtype=torch.int32),
        config=SimpleNamespace(
            speculative_capacity_reserve=0,
            speculative_fallback_policy="target_only",
        ),
        eos_token_ids=(),
        target_forward=lambda **_kwargs: None,
        target_only_forward=lambda _req: SimpleNamespace(
            next_tokens_cpu=torch.tensor([77], dtype=torch.int32),
            copy_done_event=Event(),
        ),
    )
    runtime.contexts.append_committed(
        req.uid,
        tuple(torch.zeros(1, 3, 2) for _ in range(5)),
        torch.arange(3).view(1, 3),
    )

    output = runtime.forward(Batch([req], "decode"))

    assert output.token_rows_cpu[0].tolist() == [77]
    assert output.host_committed == (False,)
    assert runtime.has_active_transactions is False
    assert runtime.metrics_snapshot()["fallback_reasons"] == {
        "capacity_reserve": 1
    }


def test_runtime_error_fallback_logs_the_precommit_exception(monkeypatch):
    from freetoken.core import Batch, Req, SamplingParams
    import freetoken.scheduler.dflash2_runtime as runtime_module

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=117,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )

    class Event:
        def synchronize(self):
            pass

    runtime = runtime_module.DFlash2EagerRuntime(
        engine=SimpleNamespace(
            device=torch.device("cpu"),
            linear_state_pool=None,
        ),
        cache_manager=SimpleNamespace(available_size=64),
        token_pool=torch.zeros((1, 32), dtype=torch.int32),
        config=SimpleNamespace(
            speculative_capacity_reserve=0,
            speculative_fallback_policy="target_only",
        ),
        eos_token_ids=(),
        target_forward=lambda **_kwargs: None,
        target_only_forward=lambda _req: SimpleNamespace(
            next_tokens_cpu=torch.tensor([77], dtype=torch.int32),
            copy_done_event=Event(),
        ),
    )
    runtime.contexts.append_committed(
        req.uid,
        tuple(torch.zeros(1, 3, 2) for _ in range(5)),
        torch.arange(3).view(1, 3),
    )
    monkeypatch.setattr(
        runtime,
        "_run_speculative",
        lambda _req: (_ for _ in ()).throw(RuntimeError("draft exploded")),
    )
    warnings = []
    monkeypatch.setattr(
        runtime_module.logger,
        "warning_rank0",
        lambda message, *args: warnings.append((message, args)),
    )

    output = runtime.forward(Batch([req], "decode"))

    assert output.token_rows_cpu[0].tolist() == [77]
    assert runtime.metrics_snapshot()["fallback_reasons"] == {"runtime_error": 1}
    assert len(warnings) == 1
    assert warnings[0][1][0] == "RuntimeError"
    assert str(warnings[0][1][1]) == "draft exploded"


def test_repeated_runtime_failures_open_request_safe_circuit_breaker(monkeypatch):
    from freetoken.core import Batch, Req, SamplingParams
    import freetoken.scheduler.dflash2_runtime as runtime_module

    class Event:
        def synchronize(self):
            pass

    runtime = runtime_module.DFlash2EagerRuntime(
        engine=SimpleNamespace(device=torch.device("cpu"), linear_state_pool=None),
        cache_manager=SimpleNamespace(available_size=64),
        token_pool=torch.zeros((4, 32), dtype=torch.int32),
        config=SimpleNamespace(
            speculative_capacity_reserve=0,
            speculative_fallback_policy="target_only",
        ),
        eos_token_ids=(),
        target_forward=lambda **_kwargs: None,
        target_only_forward=lambda _req: SimpleNamespace(
            next_tokens_cpu=torch.tensor([77], dtype=torch.int32),
            copy_done_event=Event(),
        ),
    )
    attempts = []
    monkeypatch.setattr(
        runtime,
        "_run_speculative",
        lambda req: (
            attempts.append(req.uid),
            (_ for _ in ()).throw(RuntimeError("draft exploded")),
        )[1],
    )
    monkeypatch.setattr(runtime_module.logger, "warning_rank0", lambda *_args: None)

    for uid in range(4):
        req = Req(
            input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
            table_idx=uid,
            cached_len=3,
            output_len=16,
            uid=uid,
            sampling_params=SamplingParams(max_tokens=16),
            cache_handle=None,
        )
        runtime.contexts.append_committed(
            req.uid,
            tuple(torch.zeros(1, 3, 2) for _ in range(5)),
            torch.arange(3).view(1, 3),
        )
        runtime.forward(Batch([req], "decode"))

    assert attempts == [0, 1, 2]
    assert runtime.metrics_snapshot()["fallback_reasons"] == {
        "circuit_open": 1,
        "runtime_error": 3,
    }


def test_cancel_aborts_active_target_and_context_transactions():
    from freetoken.core import Req, SamplingParams
    from freetoken.scheduler.cache import CacheManager
    from freetoken.scheduler.dflash2_runtime import DFlash2EagerRuntime
    from freetoken.scheduler.transaction import SpeculativeStateTransaction

    page_table = torch.full((2, 64), -1, dtype=torch.int32)
    cache = CacheManager(32, 1, page_table, "naive")
    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=18,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )
    runtime = DFlash2EagerRuntime(
        engine=SimpleNamespace(
            device=torch.device("cpu"),
            linear_state_pool=None,
        ),
        cache_manager=cache,
        token_pool=torch.zeros((2, 64), dtype=torch.int32),
        config=SimpleNamespace(
            speculative_capacity_reserve=0,
            speculative_fallback_policy="target_only",
        ),
        eos_token_ids=(),
        target_forward=lambda **_kwargs: None,
        target_only_forward=lambda _req: None,
    )
    runtime.contexts.append_committed(
        req.uid,
        tuple(torch.zeros(1, 3, 2) for _ in range(5)),
        torch.arange(3).view(1, 3),
    )
    resource = runtime.contexts.begin_tentative(req.uid, expected_tokens=8)
    resource.stage(
        tuple(torch.ones(1, 8, 2) for _ in range(5)),
        torch.arange(3, 11).view(1, 8),
    )
    transaction = SpeculativeStateTransaction.begin_dflash2(
        req=req,
        verify_token_count=8,
        target_cache=cache,
        draft_kv=resource,
    )
    runtime._active_transactions[req.uid] = transaction

    runtime.cancel(req.uid)

    assert runtime.has_active_transactions is False
    assert req.input_ids.tolist() == [1, 2, 3, 9]
    assert cache.available_size == 32
    assert runtime.contexts.has_context(req.uid) is False


def test_dflash2_target_forward_reads_transaction_slots_from_page_table():
    from freetoken.core import Req, SamplingParams
    from freetoken.scheduler.scheduler import Scheduler

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=119,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )
    req.linear_slot_idx = 4
    transaction = SimpleNamespace(state_start_len=3)
    observed = {}
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.device = torch.device("cpu")
    scheduler.dflash2_runtime = SimpleNamespace(
        active_transaction=lambda _uid: transaction
    )
    scheduler.engine = SimpleNamespace(
        page_table=torch.arange(32, dtype=torch.int32).view(1, 32),
        attn_backend=SimpleNamespace(
            prepare_metadata=lambda batch: observed.setdefault("batch", batch)
        ),
        forward_dflash2_target=lambda batch: ("logits", batch),
    )

    result = Scheduler._forward_dflash2_target(
        scheduler,
        req=req,
        input_ids=torch.arange(8, dtype=torch.int64),
        positions=torch.arange(3, 11, dtype=torch.int64),
        phase="verify",
    )

    batch = observed["batch"]
    assert batch.out_loc.tolist() == list(range(3, 11))
    assert batch.reqs[0].cached_len == 3
    assert batch.reqs[0].device_len == 11
    assert result[0] == "logits"


def test_target_only_fallback_writes_sample_at_pre_forward_position():
    from freetoken.core import Req, SamplingParams
    from freetoken.scheduler.scheduler import Scheduler

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 9], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=19,
        sampling_params=SamplingParams(max_tokens=16),
        cache_handle=None,
    )
    allocated = []
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.device = torch.device("cpu")
    scheduler.token_pool = torch.zeros((1, 32), dtype=torch.int32)
    scheduler.token_pool[0, :4] = req.input_ids
    scheduler.cache_manager = SimpleNamespace(
        allocate_paged=lambda requests: allocated.extend(requests)
    )

    def forward_batch(batch, _args):
        assert batch.disable_cuda_graph is True
        batch.reqs[0].complete_one()
        return SimpleNamespace(next_tokens_gpu=torch.tensor([88], dtype=torch.int32))

    scheduler.engine = SimpleNamespace(
        page_table=torch.arange(32, dtype=torch.int32).view(1, 32),
        attn_backend=SimpleNamespace(prepare_metadata=lambda _batch: None),
        sampler=SimpleNamespace(prepare=lambda _batch: None),
        forward_batch=forward_batch,
    )

    Scheduler._forward_dflash2_target_only(scheduler, req)

    assert allocated == [req]
    assert req.device_len == 5
    assert scheduler.token_pool[0, 4].item() == 88
    assert scheduler.token_pool[0, 5].item() == 0

