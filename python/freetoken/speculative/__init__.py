"""Engine-independent speculative-decoding components."""

from .dflash2 import (
    AnchorMaskInputs,
    DFlash2Selection,
    build_anchor_mask_inputs,
    grouped_dynamic_depthwise_conv,
    materialize_proposal_distribution,
    select_dflash2_candidates,
    validate_anchor_mask_inputs,
)

__all__ = [
    "AnchorMaskInputs",
    "DFlash2Selection",
    "build_anchor_mask_inputs",
    "grouped_dynamic_depthwise_conv",
    "materialize_proposal_distribution",
    "select_dflash2_candidates",
    "validate_anchor_mask_inputs",
]
