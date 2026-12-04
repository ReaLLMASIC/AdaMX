"""E4Mt2T2: the offline AdaMX weight format (Algorithm 1 of the paper).

Each block of k elements carries 8 metadata bits: E4, the 4-bit block exponent relative to a per-channel
bias; Mt2, a 2-bit index; and T2, the 2-bit mode. The four T2 modes are
    00  FP4 elements, block maximum extended to FP6 (Mt2 picks its neighbor on the FP6 grid)
    01  FP4 elements, scale refined by a ratio in RATIOS (Mt2 is the ratio index)
    10  INT4 elements, scale refined by a ratio in RATIOS
    11  INT4 elements, block maximum extended to INT6
The encoder tries every mode at three block exponents and keeps the candidate with the lowest MSE.
"""
import torch

from .elements import E4_SPAN, FP4, INT4, block_max, extend_block_max, from_blocks, round_elements, to_blocks

RATIOS = (1.0, 1.25, 1.5, 1.75)


def _build_grid(values):
    return torch.tensor(values, dtype=torch.float32)


# 4-bit and 6-bit magnitude grids. A 6-bit index is the 4-bit index times 4 plus an offset.
FP4_GRID = _build_grid([0, 0.5, 1, 1.5, 2, 3, 4, 6])
FP6_GRID = _build_grid(
    [i / 8 for i in range(8)]
    + [1 + i / 8 for i in range(8)]
    + [2 + i / 4 for i in range(8)]
    + [4 + i / 2 for i in range(8)]
)
INT4_GRID = _build_grid([i / 4 for i in range(8)])
INT6_GRID = _build_grid([i / 16 for i in range(32)])


def _nearest(x, grid):
    """Index of the nearest grid value; ties go to the smaller value, and values beyond the grid saturate."""
    return torch.bucketize(x, (grid[:-1] + grid[1:]) / 2)


def _block_max_mode(x, grid4, grid6):
    """FP4 or INT4 elements, with the block maximum extended by a 2-bit neighborhood index."""
    grid4, grid6 = grid4.to(x.device), grid6.to(x.device)
    magnitude = x.abs()
    idx4 = _nearest(magnitude, grid4)
    # The 6-bit value must stay in the 4-value neighborhood of the 4-bit value (one below, itself, two above),
    # so that Mt2 can encode it relative to the stored 4-bit element.
    idx6 = torch.minimum(torch.maximum(_nearest(magnitude, grid6), idx4 * 4 - 1), idx4 * 4 + 2)
    sign = torch.sign(x)
    return extend_block_max(x, grid4[idx4] * sign, grid6[idx6] * sign)


def _scale_refinement_mode(w, scale, fmt):
    """FP4 or INT4 elements under the scale ratio with the lowest block error."""
    best, best_err = None, None
    for ratio in RATIOS:
        refined = scale * ratio
        candidate = round_elements(w / refined, fmt) * refined
        err = (w - candidate).square().mean(dim=-1, keepdim=True)
        if best is None:
            best, best_err = candidate, err
        else:
            # Strict comparison: on equal error the smaller ratio is kept.
            best = torch.where(err < best_err, candidate, best)
            best_err = torch.minimum(err, best_err)
    return best


def _candidates(w, exp_fp, exp_int):
    """The four T2 modes in codeword order 00, 01, 10, 11, each with the block exponent it uses."""
    scale_fp, scale_int = 2 ** exp_fp, 2 ** exp_int
    yield _block_max_mode(w / scale_fp, FP4_GRID, FP6_GRID) * scale_fp, exp_fp
    yield _scale_refinement_mode(w, scale_fp, FP4), exp_fp
    yield _scale_refinement_mode(w, scale_int, INT4), exp_int
    yield _block_max_mode(w / scale_int, INT4_GRID, INT6_GRID) * scale_int, exp_int


def _flush_below_window(w_hat, exp, amax_is_nonzero):
    """Zero the blocks of a channel that fall below the E4 window anchored at its largest block."""
    # Blocks of one output channel lie along dim -2. The window holds the exponents within 15 of the largest.
    top = torch.where(amax_is_nonzero, exp, torch.full_like(exp, float("-inf"))).amax(dim=-2, keepdim=True)
    return torch.where(amax_is_nonzero & (exp < top - E4_SPAN), torch.zeros_like(w_hat), w_hat)


@torch.no_grad()
def quantize_weight(weight, block_size):
    """Search each block over four T2 modes and three exponent offsets for the lowest MSE.

    Blocks run along the last dimension, and each row (an output channel, or one token of the KV cache)
    has its own E4 window. Returns the dequantized tensor.
    """
    w, n = to_blocks(weight, block_size)
    # Base block exponents for the FP4 modes and for the INT4 modes.
    log2_amax = torch.log2(block_max(w))
    exp_fp = torch.ceil(log2_amax - torch.log2(w.new_tensor(FP4[2])))
    exp_int = torch.ceil(log2_amax - torch.log2(w.new_tensor(INT4[2])))

    # Candidates in order: offset -1, 0, +1, and within each offset T2 = 00, 01, 10, 11.
    # Strict comparison: on equal error the earlier candidate is kept.
    best, best_err, best_exp = None, None, None
    for offset in (-1, 0, 1):
        candidates = _candidates(w, (exp_fp + offset).clamp(min=-127), (exp_int + offset).clamp(min=-127))
        for candidate, exp in candidates:
            err = (w - candidate).square().mean(dim=-1, keepdim=True)
            if best is None:
                best, best_err, best_exp = candidate, err, exp
            else:
                better = err < best_err
                best = torch.where(better, candidate, best)
                best_exp = torch.where(better, exp, best_exp)
                best_err = torch.where(better, err, best_err)

    best = _flush_below_window(best, best_exp, w.abs().amax(dim=-1, keepdim=True) > 0)
    return from_blocks(best, n)
