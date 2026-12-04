"""E4M1Mt2N1: the online AdaMX activation format.

Each block of k elements carries 8 metadata bits: E4, the 4-bit block exponent relative to a per-token
bias; M1, a 1-bit scale mantissa; Mt2 and N1, which together encode the block maximum in FP6 without loss.
"""
import torch

from .elements import E4_SPAN, FP4, FP6, block_max, extend_block_max, from_blocks, round_elements, to_blocks


def _two_level_scale(blocks):
    """Round-to-nearest E4M1 block scale over a per-token bias anchored at the token's largest block.

    blocks: (..., blocks, k), the blocks of one token along dim -2. Returns the scale of each block, (..., blocks, 1).
    """
    nonzero = blocks.abs().amax(dim=-1, keepdim=True) > 0
    # The scale that maps the block maximum exactly to the FP4 maximum, written as m * 2**exp with m in [1, 2).
    ideal = block_max(blocks) / FP4[2]
    exp = torch.floor(torch.log2(ideal))
    # M1: round m to 1.0, 1.5 or 2.0. After rounding, the block maximum over the scale is at most 7.5,
    # which the FP6 block maximum still represents.
    mantissa = torch.round(ideal / 2 ** exp * 2) / 2

    # A mantissa of 2.0 does not fit in one bit: store it as 1.0 with the exponent raised by one.
    carry = mantissa >= 2
    mantissa = torch.where(carry, mantissa / 2, mantissa)
    exp = exp + carry.type(exp.dtype)

    # Per-token bias max(E_min, E_max - 15) over the nonzero blocks. All-zero blocks are excluded.
    emin = torch.where(nonzero, exp, torch.full_like(exp, float("inf"))).amin(dim=-2, keepdim=True)
    emax = torch.where(nonzero, exp, torch.full_like(exp, float("-inf"))).amax(dim=-2, keepdim=True)
    bias = torch.maximum(emin, emax - E4_SPAN)
    bias = torch.where(torch.isinf(bias), torch.zeros_like(bias), bias)  # an all-zero token
    # E4 = exp - bias must lie in [0, 15].
    return mantissa * 2 ** torch.minimum(torch.maximum(exp, bias), bias + E4_SPAN)


@torch.no_grad()
def quantize_activation(x, block_size):
    """Quantize along the last dimension. N1 makes the FP6 block maximum lossless."""
    blocks, n = to_blocks(x, block_size)
    scale = _two_level_scale(blocks)
    scaled = blocks / scale
    # FP4 elements, except that the block maximum takes its round-to-nearest FP6 value (Mt2 and N1).
    out = extend_block_max(scaled, round_elements(scaled, FP4), round_elements(scaled, FP6))
    return from_blocks(out * scale, n)
