"""Native in-process MiniMax H3 model and inference primitives."""

from .architecture import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
    MiniMaxH3Architecture,
)
from .denoise import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
from .dit import MiniMaxH3DiT
from .packed_sequence import minimax_h3_packed_sequence
from .packed_tokens import (
    minimax_h3_patchify_video_latent,
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from .task_profiles import (
    MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES,
    MiniMaxH3TaskProfile,
    minimax_h3_task_profile,
)
from .weight_loading import load_minimax_h3_dit_weights

__all__ = [
    "MINIMAX_H3_ADALN_MODALITY_NUM",
    "MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES",
    "MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT",
    "MiniMaxH3Architecture",
    "MiniMaxH3DenoiseBranch",
    "MiniMaxH3DiT",
    "MiniMaxH3TaskProfile",
    "minimax_h3_packed_sequence",
    "minimax_h3_denoise_loop",
    "minimax_h3_patchify_video_latent",
    "minimax_h3_task_profile",
    "minimax_h3_unpack_audio_tokens",
    "minimax_h3_unpatchify_video_tokens",
    "load_minimax_h3_dit_weights",
]
