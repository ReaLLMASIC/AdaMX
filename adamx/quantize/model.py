import sys

import torch
import torch.nn as nn
from tqdm import tqdm

from .activation import quantize_activation
from .weight import quantize_weight


def _quantized_layers(model):
    """Decoder linear layers. lm_head and embeddings stay in full precision."""
    for name, module in model.named_modules():
        lowered = name.lower()
        if isinstance(module, nn.Linear) and "lm_head" not in lowered and "embed" not in lowered:
            yield module


def quantize_weights(model, block_size, device="cuda"):
    """Quantize all weights in place, one layer at a time on `device`."""
    for module in tqdm(list(_quantized_layers(model)), desc="Quantizing weights"):
        weight = module.weight.data
        module.weight.data = quantize_weight(weight.to(device).float(), block_size).to(weight)


def register_activation_hooks(model, block_size):
    """Quantize the input of every quantized linear layer during inference."""

    def hook(_module, args):
        # args[0] is (batch, tokens, features); each token gets its own bias.
        x = args[0]
        return (quantize_activation(x.float(), block_size).to(x.dtype),) + args[1:]

    return [module.register_forward_pre_hook(hook) for module in _quantized_layers(model)]


def _quantize_kv(x, block_size):
    """Weight format along the last dimension, with one E4 window per row (one token)."""
    return quantize_weight(x.float(), block_size).to(x.dtype)


def register_kv_hooks(model, block_size):
    """Quantize what each attention layer caches: K after RoPE and the v_proj output V."""
    hooks, patched = [], set()
    for module in model.modules():
        if not (hasattr(module, "k_proj") and hasattr(module, "v_proj")):
            continue
        # V: the v_proj output (batch, tokens, kv_heads * head_dim), one row per token.
        hooks.append(module.v_proj.register_forward_hook(lambda _m, _args, out: _quantize_kv(out, block_size)))

        # K is rotated by a module-level function right before it is cached.
        modeling = sys.modules[type(module).__module__]
        if modeling.__name__ in patched:
            continue
        patched.add(modeling.__name__)
        rope = modeling.apply_rotary_pos_emb

        def apply_rotary_pos_emb(q, k, *args, _rope=rope, **kwargs):
            q, k = _rope(q, k, *args, **kwargs)
            # k is (batch, kv_heads, tokens, head_dim). Quantize one row per token, as for V; Q is unchanged.
            b, h, s, d = k.shape
            k = _quantize_kv(k.transpose(1, 2).reshape(b, s, h * d), block_size)
            return q, k.view(b, s, h, d).transpose(1, 2)

        modeling.apply_rotary_pos_emb = apply_rotary_pos_emb
    return hooks


def quantize_model(model, block_size, quantize_kv=False):
    """AdaMX-16 (block_size=16, 4.5 EBW) or AdaMX-32 (block_size=32, 4.25 EBW).

    With quantize_kv, the KV cache is also stored in the weight format at the same block size.
    """
    quantize_weights(model, block_size)
    hooks = register_activation_hooks(model, block_size)
    if quantize_kv:
        hooks += register_kv_hooks(model, block_size)
    return hooks
