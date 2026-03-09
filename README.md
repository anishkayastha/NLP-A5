# AT82.05 NLP — Assignment 5: DPO Fine-Tuning & LLM-as-a-Judge

## DPO — Direct Preference Optimization

Direct Preference Optimization (DPO) is a technique for fine-tuning language models using preference data, allowing the model to learn from human feedback without requiring Reinforcement Learning (RL).

Unlike traditional Reinforcement Learning with Human Feedback (RLHF), which relies on a reward model and complex optimization steps (like PPO), DPO directly optimizes the model's responses based on comparisons between preferred and rejected outputs.

### Why use it?

- **Simpler Training** — Eliminates the need for reinforcement learning (no reward model or PPO required)
- **More Stable Optimization** — Avoids instability issues common in RLHF training
- **Better Alignment** — Models trained with DPO align more naturally with human preferences
- **Computationally Efficient** — Requires fewer resources compared to RLHF

---

## Dataset

This project uses the [`jondurbin/truthy-dpo-v0.1`](https://huggingface.co/datasets/jondurbin/truthy-dpo-v0.1) dataset, which is publicly available on **Hugging Face**. It contains 1,016 preference pairs specifically designed to improve model truthfulness.

---

## Model

**Base model:** `Qwen/Qwen2.5-1.5B-Instruct`

**DPO fine-tuned model:** available on Hugging Face [here](https://huggingface.co/anishkayastha/qwen2.5-truthy-dpo) 🤗

### Training Hyperparameters

| Parameter                   | Value    |
| --------------------------- | -------- |
| Learning Rate               | 5e-5     |
| Beta                        | 0.1      |
| Batch Size                  | 1        |
| Gradient Accumulation Steps | 8        |
| Max Steps                   | 1000     |
| Max Length                  | 256      |
| Precision                   | bfloat16 |

### Training Results

| Run | Learning Rate | Beta | Max Steps | Final Loss |
| --- | ------------- | ---- | --------- | ---------- |
| 1   | 5e-5          | 0.1  | 1000      | 0.0152     |

**Training Loss Curve:**

![Training Loss](trainLoss.png)

---

## Task 4 — LLM-as-a-Judge Evaluation

The fine-tuned DPO model is evaluated against the base model using the [AlpacaEval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) benchmark. 15 prompts are sampled from the `helpful_base` subset, responses are generated from both models, and **Groq (llama-3.3-70b-versatile)** is used as the automatic judge.

### Judge Model — `llama-3.3-70b-versatile` via Groq

[Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) is Meta's open-source 70 billion parameter instruction-tuned model, served via the [Groq](https://console.groq.com) inference API. It is competitive with GPT-4o-mini and Gemini 1.5 Flash on most benchmarks, making it a capable and cost-effective judge for pairwise preference evaluation. It was chosen here as a free alternative to proprietary judges like GPT-4, while still providing consistent and reliable verdicts for the 3-way classification task (Model A / Model B / Tie).

### Evaluation Results

| Metric                  | Value     |
| ----------------------- | --------- |
| Total samples evaluated | 15        |
| Model A (Base) wins     | 13        |
| Model B (DPO) wins      | 2         |
| Ties                    | 0         |
| **DPO Model Win Rate**  | **13.3%** |

**Formula:** (2 + 0.5 × 0) / 15 × 100 = **13.3%**

❌ DPO training did not clearly improve the model on AlpacaEval.

> **Analysis:** The DPO model was trained on truthfulness preference data, which improved factual accuracy but caused over-caution on general helpfulness tasks, a known trade-off when fine-tuning on domain-specific preference data.

| Sample ID | Instruction (Truncated)                                         | Winner (Judge) |
| --------- | --------------------------------------------------------------- | -------------- |
| 1         | Hi, I'm in the mood for a Bloody Mary. Can you give me a rec... | Model A        |
| 2         | I have a hard time falling asleep. Is there any type of mus...  | Model A        |
| 3         | Hi, I recently inherited a S&W 1006 and I don't even know ho... | Model B        |
| 4         | How do I take care of a wooden table?                           | Model A        |
| 5         | What is a scary Halloween costume idea?                         | Model A        |
| 6         | Hi, I need to find the area of a 20 sided die for my math ho... | Model A        |
| 7         | What is Gremolata?                                              | Model A        |
| 8         | I'm trying to learn how to install window blinds.               | Model A        |
| 9         | I like to host guests at my home from time to time, and I am... | Model B        |
| 10        | Why do a lot of Scientists not believe in God or Satan?         | Model A        |
| 11        | does the dinosaurs really exist?                                | Model A        |
| 12        | Please tell me about pearls. Where are they found?              | Model A        |
| 13        | Who was the first lead vocal for the rock band Starship?        | Model A        |
| 14        | How can I spice things up in the bedroom?                       | Model A        |
| 15        | what are some good ways to spread ashes?                        | Model A        |

**Demo:**

![Demo](demo.gif)

---

## How to Run

```bash
# 1. Navigate to the project folder
cd A5

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install gradio transformers torch accelerate datasets groq pandas

# 4. Run the app
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.

You will need:

- A **Groq API key** from https://console.groq.com
