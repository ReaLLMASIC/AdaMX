"""WikiText-2 perplexity with non-overlapping 2048-token windows."""
import math

import torch
from datasets import load_dataset
from tqdm import tqdm

WINDOW = 2048


@torch.no_grad()
def evaluate_perplexity(model, tokenizer):
    # The test split is joined into one token stream and cut into consecutive windows; the last one may be shorter.
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids.to(model.device)

    # Each window's mean next-token loss is weighted by its length, as in the Hugging Face perplexity
    # recipe with the stride equal to the window.
    total_nll = 0.0
    for begin in tqdm(range(0, ids.size(1), WINDOW), desc="Perplexity"):
        window = ids[:, begin:begin + WINDOW]
        total_nll += model(window, labels=window).loss.item() * window.size(1)
    return {"perplexity": math.exp(total_nll / ids.size(1)), "tokens": ids.size(1)}
