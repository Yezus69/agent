"""Low-latency, trainable perception for the online act path.

This module deliberately has no dependency on the semantic target encoder.  The
act path stays small, trainable, and safe to construct in an emulator worker.
Both encoders accept their wire dtypes (``uint8`` video and ``int16`` audio),
perform normalization internally, and place inputs on the module's device.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import torch
from torch import nn

ACT_HEIGHT: Final = 90
ACT_WIDTH: Final = 160
RGB_CHANNELS: Final = 3
FRAME_STACK_SIZE: Final = 4
ACT_INPUT_CHANNELS: Final = RGB_CHANNELS * FRAME_STACK_SIZE
ACT_EMBEDDING_DIM: Final = 512

AUDIO_SAMPLE_RATE: Final = 16_000
AUDIO_EMBEDDING_DIM: Final = 64
DEFAULT_N_FFT: Final = 400
DEFAULT_HOP_LENGTH: Final = 160
DEFAULT_MEL_BINS: Final = 64


def _positive_int(value: object, name: str) -> int:
    """Return *value* as an integer, rejecting booleans and non-positive values."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalization_groups(channels: int, *, maximum: int = 32) -> int:
    """Choose the largest small GroupNorm divisor for a configured width."""

    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    raise AssertionError("every positive integer is divisible by one")


class _VisualConvBlock(nn.Sequential):
    """Stride-two convolution used by :class:`ActPathEncoder`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(_normalization_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class ActPathEncoder(nn.Module):
    """Encode a four-frame RGB stack into a 512-dimensional act feature.

    Input is an exact ``torch.uint8[B, 4, 90, 160, 3]`` tensor.  Keeping the
    public boundary in the framebuffer's native NHWC dtype avoids an extra
    float copy in collectors.  Internally the frame and RGB axes are fused and
    represented as a channels-last ``[B, 12, 90, 160]`` activation for the fast
    cuDNN path.  Inputs are copied to the module's device, non-blockingly when a
    pinned CPU tensor permits it; the constructor never selects a GPU itself.

    The default network has exactly 15,876,416 trainable parameters.  Frame
    history belongs to the collector and must be reset at episode boundaries;
    this stateless module cannot leak frames between episodes.
    """

    def __init__(
        self,
        *,
        frame_height: int = ACT_HEIGHT,
        frame_width: int = ACT_WIDTH,
        frame_stack: int = FRAME_STACK_SIZE,
        frame_channels: int = RGB_CHANNELS,
        output_dim: int = ACT_EMBEDDING_DIM,
        base_channels: int = 64,
        widths: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.frame_height = _positive_int(frame_height, "frame_height")
        self.frame_width = _positive_int(frame_width, "frame_width")
        self.frame_stack = _positive_int(frame_stack, "frame_stack")
        self.frame_channels = _positive_int(frame_channels, "frame_channels")
        self.output_dim = _positive_int(output_dim, "output_dim")
        self.embedding_dim = self.output_dim
        base_channels = _positive_int(base_channels, "base_channels")
        if widths is None:
            configured_widths = tuple(base_channels * (2**stage) for stage in range(4))
        else:
            if isinstance(widths, (str, bytes)) or not isinstance(widths, Sequence):
                raise TypeError("widths must be a sequence of four positive integers")
            configured_widths = tuple(
                _positive_int(width, f"widths[{index}]")
                for index, width in enumerate(widths)
            )
            if len(configured_widths) != 4:
                raise ValueError("widths must contain exactly four stages")
        self.widths = configured_widths
        self.input_channels = self.frame_stack * self.frame_channels
        self.input_shape = (
            self.frame_stack,
            self.frame_height,
            self.frame_width,
            self.frame_channels,
        )

        feature_height = self.frame_height
        feature_width = self.frame_width
        for _ in self.widths:
            feature_height //= 2
            feature_width //= 2
        if feature_height <= 0 or feature_width <= 0:
            raise ValueError(
                "frame_height and frame_width must each survive four stride-two stages"
            )

        blocks: list[nn.Module] = []
        in_channels = self.input_channels
        for width in self.widths:
            blocks.append(_VisualConvBlock(in_channels, width))
            in_channels = width
        self.features = nn.Sequential(
            *blocks,
        )
        self.projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(
                self.widths[-1] * feature_height * feature_width,
                self.output_dim,
            ),
            nn.LayerNorm(self.output_dim),
        )

        # Conv weights start in the same format used by forward().  A later
        # model.to(device=...) preserves this format.
        self.to(memory_format=torch.channels_last)

    @property
    def parameter_count(self) -> int:
        """Number of trainable parameters in the visual encoder."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def _validate_frames(self, frames_u8: torch.Tensor) -> None:
        if not isinstance(frames_u8, torch.Tensor):
            raise TypeError("frames_u8 must be a torch.Tensor")
        if frames_u8.dtype != torch.uint8:
            raise TypeError(
                f"frames_u8 must have dtype torch.uint8, got {frames_u8.dtype}"
            )
        if frames_u8.ndim != 5:
            raise ValueError(
                f"frames_u8 must have shape [B, {', '.join(map(str, self.input_shape))}], "
                f"got rank {frames_u8.ndim}"
            )
        if frames_u8.shape[0] <= 0:
            raise ValueError("frames_u8 batch dimension must be non-empty")
        actual = tuple(frames_u8.shape[1:])
        if actual != self.input_shape:
            raise ValueError(
                f"frames_u8 must have shape [B, {', '.join(map(str, self.input_shape))}], "
                f"got {tuple(frames_u8.shape)}"
            )

    def forward(self, frames_u8: torch.Tensor) -> torch.Tensor:
        """Return ``float[B, 512]`` features for a validated framebuffer batch."""

        self._validate_frames(frames_u8)
        first_weight = self.features[0][0].weight
        non_blocking = frames_u8.device.type != "cpu" or frames_u8.is_pinned()
        frames = frames_u8.to(device=first_weight.device, non_blocking=non_blocking)

        # Materialize only the inexpensive uint8 representation.  The final
        # permutation is a channels-last NCHW view, and dtype conversion keeps
        # that memory layout for cuDNN.
        batch_size = frames.shape[0]
        frames = frames.permute(0, 2, 3, 1, 4).contiguous()
        frames = frames.view(
            batch_size,
            self.frame_height,
            self.frame_width,
            self.input_channels,
        ).permute(0, 3, 1, 2)
        activations = frames.to(dtype=first_weight.dtype)
        activations = activations.contiguous(memory_format=torch.channels_last)
        activations.mul_(2.0 / 255.0).sub_(1.0)

        return self.projection(self.features(activations))


def _mel_filterbank(
    *,
    sample_rate: int,
    n_fft: int,
    n_mels: int,
) -> torch.Tensor:
    """Build a triangular, area-normalized HTK mel filter bank."""

    frequencies = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)

    def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(torch.tensor(0.0))
    mel_max = hz_to_mel(torch.tensor(sample_rate / 2.0))
    band_edges = mel_to_hz(torch.linspace(mel_min, mel_max, n_mels + 2))

    lower_edges = band_edges[:-2, None]
    centers = band_edges[1:-1, None]
    upper_edges = band_edges[2:, None]
    lower_slopes = (frequencies - lower_edges) / (centers - lower_edges)
    upper_slopes = (upper_edges - frequencies) / (upper_edges - centers)
    filters = torch.clamp(torch.minimum(lower_slopes, upper_slopes), min=0.0)

    # Equal-energy normalization prevents high-frequency filters (which span
    # more Hz) from dominating before the learned convolution sees them.
    filters *= 2.0 / (upper_edges - lower_edges)
    return filters


class _AudioConvBlock(nn.Sequential):
    """Small stride-two convolution for log-mel features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        groups = min(8, out_channels)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )


class AudioEncoder(nn.Module):
    """Encode signed 16 kHz PCM into a 64-dimensional log-mel feature.

    Present audio must be ``torch.int16[B, samples]`` with non-empty batch and
    sample axes.  Waveforms shorter than one analysis window are zero-padded,
    so a single emulator audio chunk remains valid.  Passing ``None`` returns a
    zero embedding on this module's device; provide ``batch_size`` when more
    than one missing stream is being encoded.  :meth:`encode_optional` also
    returns a boolean availability mask, allowing downstream code to distinguish
    absent audio from real silence without changing the fixed feature width.
    """

    embedding_dim: Final = AUDIO_EMBEDDING_DIM

    def __init__(
        self,
        *,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_mels: int = DEFAULT_MEL_BINS,
    ) -> None:
        super().__init__()
        self.sample_rate = _positive_int(sample_rate, "sample_rate")
        self.n_fft = _positive_int(n_fft, "n_fft")
        self.hop_length = _positive_int(hop_length, "hop_length")
        self.n_mels = _positive_int(n_mels, "n_mels")
        if self.n_fft < 4:
            raise ValueError("n_fft must be at least 4")
        if self.hop_length > self.n_fft:
            raise ValueError("hop_length must not exceed n_fft")
        if self.n_mels > self.n_fft // 2:
            raise ValueError("n_mels must not exceed n_fft // 2")

        self.register_buffer(
            "analysis_window",
            torch.hann_window(self.n_fft, periodic=True),
        )
        self.register_buffer(
            "mel_filters",
            _mel_filterbank(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
            ),
        )
        self.features = nn.Sequential(
            _AudioConvBlock(1, 16),
            _AudioConvBlock(16, 32),
            _AudioConvBlock(32, AUDIO_EMBEDDING_DIM),
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(start_dim=1),
            nn.LayerNorm(AUDIO_EMBEDDING_DIM),
        )
        self.to(memory_format=torch.channels_last)

    def _missing(self, batch_size: int) -> torch.Tensor:
        batch_size = _positive_int(batch_size, "batch_size")
        output_weight = self.features[-1].weight
        return torch.zeros(
            (batch_size, AUDIO_EMBEDDING_DIM),
            device=output_weight.device,
            dtype=output_weight.dtype,
        )

    @staticmethod
    def _validate_audio(audio_i16: torch.Tensor) -> None:
        if not isinstance(audio_i16, torch.Tensor):
            raise TypeError("audio_i16 must be a torch.Tensor or None")
        if audio_i16.dtype != torch.int16:
            raise TypeError(
                f"audio_i16 must have dtype torch.int16, got {audio_i16.dtype}"
            )
        if audio_i16.ndim != 2:
            raise ValueError(
                f"audio_i16 must have shape [B, samples], got rank {audio_i16.ndim}"
            )
        if audio_i16.shape[0] <= 0:
            raise ValueError("audio_i16 batch dimension must be non-empty")
        if audio_i16.shape[1] <= 0:
            raise ValueError("audio_i16 sample dimension must be non-empty")

    def _log_mel(self, audio_i16: torch.Tensor) -> torch.Tensor:
        self._validate_audio(audio_i16)
        non_blocking = audio_i16.device.type != "cpu" or audio_i16.is_pinned()
        waveforms = audio_i16.to(
            device=self.analysis_window.device,
            dtype=torch.float32,
            non_blocking=non_blocking,
        )
        waveforms = waveforms.mul(1.0 / 32_768.0)
        if waveforms.shape[1] < self.n_fft:
            waveforms = nn.functional.pad(
                waveforms,
                (0, self.n_fft - waveforms.shape[1]),
            )

        spectrum = torch.stft(
            waveforms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.analysis_window.to(dtype=waveforms.dtype),
            center=False,
            return_complex=True,
        )
        power = spectrum.real.square().add_(spectrum.imag.square())
        mel_energy = torch.matmul(self.mel_filters.to(dtype=power.dtype), power)
        log_mel = torch.log1p(mel_energy.clamp_min_(0.0))

        # Per-chunk normalization keeps gain differences bounded and has a
        # well-defined zero result for digital silence.
        mean = log_mel.mean(dim=(-2, -1), keepdim=True)
        variance = log_mel.var(dim=(-2, -1), keepdim=True, unbiased=False)
        return (log_mel - mean) * torch.rsqrt(variance + 1e-5)

    def forward(
        self,
        audio_i16: torch.Tensor | None,
        *,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Return ``float[B, 64]`` audio features or zeros for missing audio."""

        if audio_i16 is None:
            return self._missing(1 if batch_size is None else batch_size)

        self._validate_audio(audio_i16)
        if batch_size is not None:
            batch_size = _positive_int(batch_size, "batch_size")
            if batch_size != audio_i16.shape[0]:
                raise ValueError(
                    "batch_size must match audio_i16 when both are provided"
                )

        log_mel = self._log_mel(audio_i16).unsqueeze(1)
        feature_weight = self.features[0][0].weight
        log_mel = log_mel.to(dtype=feature_weight.dtype)
        log_mel = log_mel.contiguous(memory_format=torch.channels_last)
        return self.features(log_mel)

    def encode_optional(
        self,
        audio_i16: torch.Tensor | None,
        *,
        batch_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a fixed-width embedding and per-item audio availability mask."""

        embedding = self(audio_i16, batch_size=batch_size)
        available = torch.full(
            (embedding.shape[0],),
            audio_i16 is not None,
            dtype=torch.bool,
            device=embedding.device,
        )
        return embedding, available


# ``ActEncoder`` is a concise compatibility spelling for callers that do not
# need to emphasize the semantic/act split.  Both names refer to one class.
ActEncoder = ActPathEncoder


__all__ = [
    "ACT_EMBEDDING_DIM",
    "ACT_HEIGHT",
    "ACT_INPUT_CHANNELS",
    "ACT_WIDTH",
    "AUDIO_EMBEDDING_DIM",
    "AUDIO_SAMPLE_RATE",
    "ActEncoder",
    "ActPathEncoder",
    "AudioEncoder",
    "FRAME_STACK_SIZE",
    "RGB_CHANNELS",
]
