"""Zero-shot commonsense tasks and five-shot MMLU with lm-evaluation-harness."""
import lm_eval
from lm_eval.models.huggingface import HFLM

# Built-in lm-evaluation-harness tasks, used without changes to their prompts or few-shot examples.
COMMONSENSE_TASKS = ["arc_challenge", "hellaswag", "piqa", "winogrande", "boolq", "commonsense_qa"]
MMLU_CATEGORIES = ["mmlu_stem", "mmlu_humanities", "mmlu_social_sciences", "mmlu_other"]


def evaluate_commonsense(model, tokenizer, batch_size="auto"):
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    results = lm_eval.simple_evaluate(model=lm, tasks=COMMONSENSE_TASKS, num_fewshot=0)["results"]
    # Accuracy in %: acc_norm where a task reports it, acc otherwise. The average is the mean of the six tasks.
    scores = {task: 100 * results[task].get("acc_norm,none", results[task]["acc,none"]) for task in COMMONSENSE_TASKS}
    scores["average"] = sum(scores.values()) / len(scores)
    return scores


def evaluate_mmlu(model, tokenizer, batch_size="auto"):
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    output = lm_eval.simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=5)
    # lm-evaluation-harness aggregates the overall score and the four categories, weighted by question count.
    results = {**output["results"], **output.get("groups", {})}
    return {name: 100 * results[name]["acc,none"] for name in ["mmlu", *MMLU_CATEGORIES]}
