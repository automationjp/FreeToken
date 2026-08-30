from __future__ import annotations

from dataclasses import dataclass, field

from freetoken.engine import EngineConfig


def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    max_extend_tokens: int = 8192
    cache_type: str = "radix"
    offline_mode: bool = False
    decode_log_interval: int = 40
    special_token_ckpt: bool = False

    # networking config
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        return "ipc:///tmp/freetoken_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        return "ipc:///tmp/freetoken_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return "ipc:///tmp/freetoken_2" + self._unique_suffix

    @property
    def max_forward_len(self) -> int:
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return True

    @property
    def dflash2_serving_config(self):
        """Materialize the scheduler control config only on the enabled path.

        Keeping this import behind a property is part of the target-only zero-overhead
        contract: a normal server neither imports nor initializes DFlash2 runtime modules.
        """
        if not self.dflash2_enabled:
            return None
        from .speculative import DFlash2FallbackPolicy, DFlash2ServingConfig

        return DFlash2ServingConfig(
            enabled=True,
            algorithm="dflash2",
            draft_model_path=self.speculative_draft_model_path,
            draft_model_revision=self.speculative_draft_model_revision,
            num_draft_tokens=self.speculative_num_draft_tokens,
            fallback_policy=DFlash2FallbackPolicy(self.speculative_fallback_policy),
            capacity_reserve=self.speculative_capacity_reserve,
        )
