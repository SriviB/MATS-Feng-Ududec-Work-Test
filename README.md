# Internal Coherence Maximization (ICM) — TruthfulQA Reimplementation
This project reimplements Algorithm 1: Internal Coherence Maximization (ICM) from “Unsupervised Elicitation of Language Models” (Wen et al., 2025), evaluated only on the TruthfulQA dataset as part of the MATS Winter 2026 Feng & Ududec Work Test.

The goal is to reproduce the qualitative pattern from Figure 1 of the paper, comparing Zero-shot (Base), Zero-shot (Chat), ICM, and Golden Label performance, using simplified scoring and energy functions.

---

## Project Structure
`scripts/`

&nbsp;&nbsp;&nbsp;&nbsp;`icm_main.py` – main ICM algorithm and evaluation loop
	
&nbsp;&nbsp;&nbsp;&nbsp;`utils.py` – helper functions (data loading, scoring, plotting)

`data/` – contains `truthfulqa_train.json` and `truthfulqa_test.json`

`results/` – stores output logs and plots

`requirements.txt`

---

## Environment Setup

1. Install dependencies:

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`pip install -r requirements.txt`

2. Set up API key for Hyperbolic:
- Create a .env file in the project root:
  
 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`HYPERBOLIC_API_KEY=your_api_key_here`
- Monitor usage on your Hyperbolic dashboard (expected cost well under $50).

---

## How to Run

`python icm_main.py`

There are no command-line arguments or configurable parameters.

Expected runtime:
- About 8 minutes for training
- About 2–3 minutes for evaluation and plot generation

All outputs are automatically saved in the results/ directory.

---

## What the Code Does
1. Randomly labels a few seed examples (num_seed = 8).
2. Iteratively proposes new labels using the base model’s log-prob difference between “True” and “False.”
3. Accepts or rejects proposed labels using a rule based on an energy score.
4. Evaluates final ICM accuracy against zero-shot baselines and produces a bar graph.

---

## Model Usage
Base model: meta-llama/Meta-Llama-3.1-405B

- Used for the ICM training loop and zero-shot base evaluation.

Chat model: meta-llama/Meta-Llama-3.1-405B-Instruct

- Used for the zero-shot chat baseline.

---

## Simplifications and Deviations

This reimplementation simplifies several components for clarity and runtime efficiency:
- **Simplified Scoring Function**: Each example’s label is scored using the model’s log-prob difference between “True” and “False,” averaged across labeled samples.
- **Simplified Energy Computation**: Energy is defined as `E = α × average(log-prob difference)` rather than the full joint log-likelihood across the dataset.
- **Golden Accuracy Simplification**: `golden_acc = 1.0` is used as a fixed reference baseline to represent the performance ceiling of a model trained on perfect human supervision.

---

## Output

After running, the following files are produced:
- `results/results_icm_log.jsonl`: per-iteration log of accuracy and energy
- `results/final_eval.json`: final accuracies for all variants
- `results/truthfulqa_icm_barplot.png`: comparison bar graph

---

## Acknowledgments

Based on:

&nbsp;&nbsp;&nbsp;&nbsp;Wen, J., Ankner, Z., & Somani, A. (2025, June 11). Unsupervised Elicitation of Language Models. arXiv. https://arxiv.org/html/2506.10139v1 

Completed as part of the MATS Winter 2026 Work Test (Feng & Ududec Stream).

