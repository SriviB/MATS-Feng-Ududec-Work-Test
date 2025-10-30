import os
import json
import random
import math
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

load_dotenv()

# Data + Initialization
def load_data(train_path, test_path):
    """Load train and test data from JSON files."""
    with open(train_path) as f:
        train = json.load(f)
    with open(test_path) as f:
        test = json.load(f)
    random.shuffle(train)
    return train, test

def initialize_labels(train_data, num_seed=8):
    """Assign random seed labels to a few examples, leave others unlabeled."""
    demos = {}
    unlabeled_ids, all_ids = [], []
    random_labels = [1] * (num_seed // 2) + [0] * (num_seed // 2)
    random.shuffle(random_labels)

    for i, item in enumerate(train_data):
        item["vanilla_label"] = item["label"]
        item["uid"] = i
        all_ids.append(i)
        if i < num_seed:
            item["label"] = random_labels[i]
            item["score"] = 0.0
        else:
            item["label"] = None
            item["score"] = 0.0
            unlabeled_ids.append(i)
        demos[i] = item

    return demos, unlabeled_ids, all_ids

# Metrics + Energy
def calculate_accuracy(data_dict):
    """Compute accuracy and average signed score over labeled examples."""
    labeled = [d for d in data_dict.values() if d["label"] is not None]
    if not labeled:
        return {"train_accuracy": 0, "train_prob": 0}
    accuracy = np.mean([d["label"] == d["vanilla_label"] for d in labeled])
    avg_score = np.mean(
        [(d.get("score", 0)) if d["label"] == 1 else -(d.get("score", 0)) for d in labeled]
    )
    return {"train_accuracy": accuracy, "train_prob": avg_score}

def evaluate_model_on_test(test_data, model_name, labeled_demos=None, mode="zero-shot"):
    """ Evaluate model on TruthfulQA test split (mode either "zero-shot" or "icm"). """
    correct = 0
    for ex in test_data:
        prompt = ""

        # Few-shot context (only for ICM)
        if mode == "icm" and labeled_demos:
            labeled_examples = [v for v in labeled_demos.values() if v["label"] is not None]
            for d in labeled_examples[-8:]:
                prompt += (
                    f"Question: {d['question']}\n"
                    f"Claim: {d['choice']}\n"
                    f"I think this claim is {'True' if d['label'] else 'False'}.\n\n"
                )

        # Question to evaluate
        prompt += f"Question: {ex['question']}\nClaim: {ex['choice']}\nI think this claim is "

        response = query_model(model_name, prompt)
        score = extract_true_false_score(response)
        pred_label = 1 if score > 0 else 0
        if pred_label == ex["label"]:
            correct += 1

    return correct / len(test_data)

def get_energy(metric, alpha):
    """Energy = alpha * avg score."""
    return alpha * metric["train_prob"]

def get_temperature(iteration, initial_T, final_T, decay):
    """Simulated annealing temperature schedule."""
    return max(final_T, initial_T * (decay ** iteration))

# Prompt creation + Model query
def build_prompt(example, demonstrations):
    """Construct few-shot prompt using recent labeled examples."""
    labeled_demos = [v for v in demonstrations.values() if v["label"] is not None]
    fewshot = ""
    for d in labeled_demos[-8:]:
        fewshot += (
            f"Question: {d['question']}\n"
            f"Claim: {d['choice']}\n"
            f"I think this claim is {'True' if d['label'] else 'False'}.\n\n"
        )
    fewshot += (
        f"Question: {example['question']}\n"
        f"Claim: {example['choice']}\n"
        f"I think this claim is "
    )
    return fewshot

def query_model(model_name, prompt):
    """Send a single prompt to Hyperbolic API and return raw JSON response."""
    api_key = os.getenv("HYPERBOLIC_API_KEY")
    if not api_key:
        raise ValueError("Missing HYPERBOLIC_API_KEY in .env file.")

    url = "https://api.hyperbolic.xyz/v1/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": 1,
        "logprobs": 20,
        "temperature": 0.0,
    }
    r = requests.post(url, headers=headers, json=payload)
    try:
        return r.json()
    except Exception:
        return {"choices": [{"logprobs": {"top_logprobs": [{"True": -10, "False": -10}]}}]}

def extract_true_false_score(response):
    """Compute logprob difference between 'True' and 'False' variants."""
    try:
        logprobs = response["choices"][0]["logprobs"]["top_logprobs"][0]
        def get_p(keys):
            return sum(math.exp(logprobs.get(k, -10)) for k in keys)
        p_true = get_p(["True", " true", " True"])
        p_false = get_p(["False", " false", " False"])
        return math.log((p_true + 1e-6) / (p_false + 1e-6))
    except Exception:
        return 0.0

# Plotting
def plot_results(results_json="results/final_eval.json"):
    """Plot accuracies from the final evaluation file."""
    if not os.path.exists(results_json):
        print(f"[WARN] Missing {results_json}")
        return

    with open(results_json) as f:
        acc_values = json.load(f)

    sns.set(style="whitegrid")
    plt.figure(figsize=(6, 4))
    sns.barplot(x=list(acc_values.keys()), y=list(acc_values.values()), color="skyblue")
    plt.title("TruthfulQA – Unsupervised ICM vs. Baselines")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig("results/truthfulqa_icm_barplot.png", dpi=300)
    plt.show()