"""Synthetic MAGI-2 packed samples with the preview data proxy's input conventions.

Coordinates and time embeddings follow ``MAGI-2-preview/inference/pipeline/preview_data_proxy.py``
(``coords_to_cat``, ``time_token_sequence``) and ``magi2_preview.py`` (``get_coords``,
``sinusoidal_embedding_1d``). Token values and targets are random: the objective is a
wiring check, not the MAGI-2 training recipe.
"""

import math

import torch


VIDEO, AUDIO, TEXT = 0, 1, 2


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = position[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def get_coords(shape, ref_shape, offset_thw=(0, 0, 0)) -> torch.Tensor:
    """``(T*H*W, 9)`` rows of ``(t, h, w, T, H, W, ref_T, ref_H, ref_W)``."""
    ranges = [torch.arange(size, dtype=torch.float32) + offset for size, offset in zip(shape, offset_thw)]
    grid = torch.stack(torch.meshgrid(*ranges, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], dim=-1)


def build_synthetic_sample(
    config,
    *,
    seed: int,
    video_thw: tuple[int, int, int] = (2, 2, 2),
    audio_len: int = 4,
    text_len: int = 3,
) -> dict[str, torch.Tensor]:
    """One packed sample (video, audio, text) shaped for ``Magi2TransformerModel.forward``."""
    gen = torch.Generator().manual_seed(seed)
    t, h, w = video_thw
    num_video = t * h * w
    in_channels = (config.video_in_channels, config.audio_in_channels, config.text_in_channels)
    lengths = (num_video, audio_len, text_len)
    width = max(in_channels)

    x_parts, modality_parts = [], []
    for m, (length, channels) in enumerate(zip(lengths, in_channels)):
        values = torch.randn(length, channels, generator=gen)
        x_parts.append(torch.nn.functional.pad(values, (0, width - channels)))
        modality_parts.append(torch.full((length,), m, dtype=torch.long))

    coords = torch.cat(
        [
            get_coords((t, h, w), (t, h, w)),
            get_coords((audio_len, 1, 1), ((audio_len - 1) // 8 + 1, 1, 1)),
            get_coords((text_len, 1, 1), (1, 1, 1), offset_thw=(-text_len, 0, 0)),
        ]
    )

    diffusion_t = torch.rand(1, generator=gen)
    raw_t = torch.cat([diffusion_t.expand(num_video + audio_len), torch.zeros(text_len)])
    time_token_sequence = sinusoidal_embedding_1d(config.time_channel_dim, raw_t)

    out_channels = max(config.video_in_channels, config.audio_in_channels)
    target = torch.zeros(sum(lengths), out_channels)
    target[:num_video, : config.video_in_channels] = torch.randn(num_video, config.video_in_channels, generator=gen)
    target[num_video : num_video + audio_len, : config.audio_in_channels] = torch.randn(
        audio_len, config.audio_in_channels, generator=gen
    )
    return {
        "x": torch.cat(x_parts),
        "coords_mapping": coords,
        "modality_mapping": torch.cat(modality_parts),
        "time_token_sequence": time_token_sequence,
        "training_target": target,
    }
