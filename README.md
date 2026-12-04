# AdaMX: Adaptive Heterogeneity-Aware Microscaling for Efficient Low-Bit LLM Inference

This repository contains the simulated quantization workflow for AdaMX and evaluates its accuracy (WikiText-2 perplexity and downstream tasks) on Hugging Face LLMs.

## Setup

1. Create and activate a conda environment:
```bash
conda create -n adamx python=3.11
conda activate adamx
```

2. Install the package:
```bash
pip install -e .
```

3. Log in to Hugging Face to download gated models such as Llama-3.1:
```bash
hf auth login
```

## GPU Requirements

The model is loaded in BF16 on the CPU, quantized layer by layer on the first GPU, and then spread over all visible GPUs.
CPU memory must hold the full BF16 checkpoint.

| Model | BF16 checkpoint | GPUs |
|---|--:|---|
| Qwen2.5-3B | 6 GB | 1 x H100 80GB |
| Llama-3.1-8B | 16 GB | 1 x H100 80GB |
| Qwen2.5-14B | 30 GB | 1 x H100 80GB |
| Llama-3.1-70B | 141 GB | 4 x H100 80GB |

## Usage

For a fair comparison with the baselines in the paper, AdaMX quantizes the weights and input activations of all linear layers in the decoder.
In the paper's KV-cache experiments, such as RULER, AdaMX also quantizes the KV cache in the weight format. `--quantize-kv` applies the same quantization.
`--block-size 16` runs AdaMX-16 and `--block-size 32` runs AdaMX-32.

```bash
# WikiText-2 perplexity
bash scripts/run_perplexity.sh Qwen/Qwen2.5-3B 16

# Zero-shot ARC-Challenge, HellaSwag, PIQA, WinoGrande, BoolQ, CommonsenseQA, and five-shot MMLU
bash scripts/run_downstream.sh Qwen/Qwen2.5-3B 16

# Also quantize the KV cache (K after RoPE, and V) in the weight format
bash scripts/run_perplexity.sh Qwen/Qwen2.5-3B 16 --quantize-kv

# A single task, with the scores saved as JSON
adamx-eval --model meta-llama/Llama-3.1-8B --block-size 32 --task mmlu --output mmlu.json
```

## Structure

- `adamx/entry.py` - Command-line entry point (`adamx-eval`): loads, quantizes, and evaluates a model
- `adamx/quantize/` - AdaMX quantization
  - `weight.py` - E4Mt2T2 weight format: per-block search over four T2 modes and three exponent offsets (Algorithm 1)
  - `activation.py` - E4M1Mt2N1 activation format: per-token bias, E4M1 scale, lossless FP6 block maximum
  - `elements.py` - Block reshaping and element rounding
  - `model.py` - Applies AdaMX to the decoder linear layers and the KV cache
- `adamx/evaluation/` - WikiText-2 perplexity and lm-evaluation-harness tasks
- `scripts/` - Example scripts for perplexity and downstream evaluation

## Acknowledgements

We thank the authors and contributors of the following open-source projects, on which this implementation builds:

- [microxcaling](https://github.com/microsoft/microxcaling)
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
