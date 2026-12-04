"""Evaluate an AdaMX-quantized Hugging Face model."""
import argparse
import json

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoModelForCausalLM, AutoTokenizer

from .evaluation.downstream import evaluate_commonsense, evaluate_mmlu
from .evaluation.perplexity import evaluate_perplexity
from .quantize.model import quantize_model

TASKS = {"perplexity": evaluate_perplexity, "commonsense": evaluate_commonsense, "mmlu": evaluate_mmlu}


def load_quantized_model(name, block_size, quantize_kv=False):
    """Quantize on the CPU copy before dispatch, so that layers offloaded later are quantized too.

    The model is loaded in BF16 on the host, and each linear layer is quantized on the first GPU.
    accelerate then spreads the decoder layers over all visible GPUs, keeping each layer on one GPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
    quantize_model(model, block_size, quantize_kv)
    # transformers stores _no_split_modules as a set, and accelerate only honors a list.
    device_map = infer_auto_device_map(model, no_split_module_classes=list(model._no_split_modules))
    return dispatch_model(model, device_map), tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model name")
    parser.add_argument("--block-size", type=int, default=16, choices=[16, 32])
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--quantize-kv", action="store_true",
                        help="also quantize the KV cache (K after RoPE, and V) in the weight format")
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    model, tokenizer = load_quantized_model(args.model, args.block_size, args.quantize_kv)
    result = {"model": args.model, "block_size": args.block_size, "task": args.task,
              "quantize_kv": args.quantize_kv, **TASKS[args.task](model, tokenizer)}
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
