"""Adapted from the microxcaling library. Copyright (c) Microsoft Corporation. Licensed under the MIT License."""
import torch
import torch.nn.functional as F


# (mantissa bits including sign and implicit bits, exponent bits, largest value)
FP4 = (3, 2, 6.0)    # E2M1: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
FP6 = (5, 2, 7.5)    # E2M3: steps of 1/8 below 2, 1/4 in [2, 4), 1/2 in [4, 7.5]
INT4 = (4, 0, 1.75)  # sign plus 3-bit magnitude q, value q / 4

FP32_MIN_NORMAL = 2.0 ** -126

# Largest residual of the 4-bit block exponent.
E4_SPAN = 15


def to_blocks(x, block_size):
    """Split the last dimension into blocks, padding it with zeros: (..., n) to (..., blocks, k)."""
    n = x.shape[-1]
    x = F.pad(x, (0, -n % block_size))
    return x.view(*x.shape[:-1], -1, block_size), n


def from_blocks(x, n):
    """Undo to_blocks."""
    return x.flatten(-2)[..., :n]


def block_max(x):
    """Largest magnitude per block, with all-zero blocks lifted so that their log2 is finite."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    return amax + FP32_MIN_NORMAL * (amax == 0).type(amax.dtype)


def round_elements(x, fmt):
    """Round each element to the nearest value of an FP or INT format, saturating at its maximum."""
    bits, exp_bits, max_norm = fmt
    # Per-element exponent. Clipping it at the smallest normal exponent (0 for E2) gives subnormals.
    if exp_bits == 0:
        exp = torch.zeros_like(x)
    else:
        exp = torch.floor(torch.log2(x.abs() + (x == 0).type(x.dtype))).clip(min=2 - 2 ** (exp_bits - 1))
    # Scale so that one quantization step is 1, round half away from zero, and scale back.
    out = x / 2 ** exp * 2 ** (bits - 2)
    out = torch.sign(out) * torch.floor(out.abs() + 0.5)
    out = out / 2 ** (bits - 2) * 2 ** exp
    return out.clamp(-max_norm, max_norm)


def extend_block_max(x, coarse, fine):
    """Give the element with the largest coarse magnitude its fine value; ties take the lowest index.

    The block maximum is located in the coarse (4-bit) values, so a decoder that sees only the stored
    4-bit elements finds the same element. torch.argmax returns the first maximal index.
    """
    idx = coarse.abs().argmax(dim=-1, keepdim=True)
    mask = torch.zeros_like(coarse, dtype=torch.bool).scatter_(-1, idx, True)
    return torch.where(mask, fine, coarse)
