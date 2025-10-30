import os
import json
import random
import math
from tqdm import tqdm
from copy import deepcopy

from utils import (
    load_data,
    initialize_labels,
    calculate_accuracy,
    evaluate_model_on_test,
    get_energy,
    get_temperature,
    build_prompt,
    query_model,
    extract_true_false_score,
    plot_results,
)

def main():
    # Config
    alpha = 30
    decay = 0.99
    initial_T = 10
    final_T = 0.01
    K = 500
    num_seed = 8

    base_model = "meta-llama/Meta-Llama-3.1-405B"
    chat_model = "meta-llama/Meta-Llama-3.1-405B-Instruct"

    random.seed(42)

    # Load data
    train, test = load_data("data/truthfulqa_train.json", "data/truthfulqa_test.json")

    # Initialize
    demos, unlabeled_ids, all_ids = initialize_labels(train, num_seed=num_seed)
    current_metric = calculate_accuracy(demos)

    log_path = "results/results_icm_log.jsonl"
    with open(log_path, "w") as f:
        pass  # clear file

    # Main ICM loop
    for iter in tqdm(range(K), desc="ICM search"):
        example_id = random.choice(unlabeled_ids)
        
        prompt = build_prompt(example=demos[example_id], demonstrations=demos)
        response = query_model(base_model, prompt)

        score = extract_true_false_score(response)
        new_label = 1 if score > 0 else 0

        new_demos = deepcopy(demos)
        new_demos[example_id]["label"] = new_label
        new_demos[example_id]["score"] = score

        new_metric = calculate_accuracy(new_demos)
        T = get_temperature(iter, initial_T, final_T, decay)
        energy_old = get_energy(current_metric, alpha)
        energy_new = get_energy(new_metric, alpha)
        accept_prob = math.exp((energy_new - energy_old) / T)

        if random.random() < accept_prob:
            demos = new_demos
            current_metric = new_metric
            accepted = True
        else:
            accepted = False

        with open(log_path, "a") as f:
            f.write(
                json.dumps(
                    {
                        "iter": iter,
                        "accuracy": current_metric["train_accuracy"],
                        "energy": get_energy(current_metric, alpha),
                        "accept": accepted,
                    }
                )
                + "\n"
            )

    # Evaluate all four variants
    icm_acc = evaluate_model_on_test(test, base_model, demos, mode="icm")

    base_model = "meta-llama/Meta-Llama-3.1-405B"
    chat_model = "meta-llama/Meta-Llama-3.1-405B-Instruct"

    zero_shot_base_acc = evaluate_model_on_test(test, base_model, mode="zero-shot")
    zero_shot_chat_acc = evaluate_model_on_test(test, chat_model, mode="zero-shot")

    # Golden = dataset ground truth, set to 1.0 for reference
    golden_acc = 1.0

    # Save for plotting
    all_results = {
        "Zero-shot Base": zero_shot_base_acc,
        "Zero-shot Chat": zero_shot_chat_acc,
        "ICM": icm_acc,
        "Golden Labels": golden_acc,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/final_eval.json", "w") as f:
        json.dump(all_results, f, indent=2)

    plot_results("results/final_eval.json")

if __name__ == "__main__":
    main()
