from __future__ import annotations

from types import SimpleNamespace

import pytest

from freetoken.attention.base import HybridBackend
from freetoken.core import Batch
from freetoken.engine.graph import GraphRunner


@pytest.mark.parametrize(
    ("phase", "flags"),
    [
        ("prefill", (True, False, False, False, False)),
        ("decode", (False, True, False, False, False)),
        ("draft", (False, False, True, False, False)),
        ("verify", (False, False, False, True, False)),
        ("replay", (False, False, False, False, True)),
    ],
)
def test_batch_phase_flags_are_backwards_compatible(phase: str, flags: tuple[bool, ...]):
    batch = Batch(reqs=[], phase=phase)

    assert (
        batch.is_prefill,
        batch.is_decode,
        batch.is_draft,
        batch.is_verify,
        batch.is_replay,
    ) == flags


@pytest.mark.parametrize("phase", ["prefill", "draft", "verify", "replay"])
def test_cuda_graph_remains_disabled_for_every_non_decode_phase(phase: str):
    runner = GraphRunner.__new__(GraphRunner)
    runner.max_graph_bs = 8
    batch = Batch(reqs=[SimpleNamespace()], phase=phase)

    assert not runner.can_use_cuda_graph(batch)


def test_cuda_graph_decode_behavior_is_unchanged():
    runner = GraphRunner.__new__(GraphRunner)
    runner.max_graph_bs = 8
    batch = Batch(reqs=[SimpleNamespace()], phase="decode")

    assert runner.can_use_cuda_graph(batch)


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("prefill", "prefill"),
        ("verify", "prefill"),
        ("replay", "prefill"),
        ("decode", "decode"),
    ],
)
def test_hybrid_backend_routes_multitoken_phases_to_prefill(phase, expected):
    calls = []

    def backend(name):
        return SimpleNamespace(
            prepare_metadata=lambda _batch: calls.append((name, "prepare")),
            forward=lambda *_args, **_kwargs: calls.append((name, "forward")),
        )

    hybrid = HybridBackend(backend("prefill"), backend("decode"))
    batch = Batch(reqs=[], phase=phase)

    hybrid.prepare_metadata(batch)
    hybrid.forward(None, None, None, 0, batch)

    assert calls == [(expected, "prepare"), (expected, "forward")]
