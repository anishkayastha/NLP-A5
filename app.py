"""
AT82.05 NLP — Assignment 5
Task 4: LLM-as-a-Judge Evaluation with AlpacaEval
---------------------------------------------------
Run: python app.py
Requires: pip install gradio transformers torch accelerate datasets groq pandas
"""

import random
import string
import time
import torch
import pandas as pd
import gradio as gr
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from groq import Groq

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_MODEL_ID  = "Qwen/Qwen2.5-1.5B-Instruct"
DPO_MODEL_ID   = "anishkayastha/qwen2.5-truthy-dpo"
NUM_SAMPLES    = 15
SEED           = 111
MAX_NEW_TOKENS = 400

JUDGE_PROMPT_TEMPLATE = """You are a highly qualified and impartial judge evaluating two AI models. Your task is to determine which model provides a better, more accurate, and more helpful response to the user’s instruction.

User Instruction: {instruction}

Model A (Base Model): {base_model_answer}

Model B (DPO Model): {dpo_model_answer}

Evaluate both models. Output ONLY your final verdict as exactly one of the following
options, with no extra text or explanation: "Model A", "Model B", or "Tie"."""

# ── Detect device once at startup ─────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE  = torch.bfloat16
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE  = torch.float16   # MPS doesn't support bfloat16
else:
    DEVICE = "cpu"
    DTYPE  = torch.float32

print(f"Using device: {DEVICE}, dtype: {DTYPE}")

# ── Global state ───────────────────────────────────────────────────────────────
base_model     = None
base_tokenizer = None
dpo_model      = None
dpo_tokenizer  = None
samples        = None


# ── Step 1: Load AlpacaEval dataset ──────────────────────────────────────────
def load_alpaca_samples():
    global samples
    data_url = (
        "https://huggingface.co/datasets/tatsu-lab/alpaca_eval"
        "/resolve/main/alpaca_eval.json"
    )
    dataset      = load_dataset("json", data_files=data_url)
    helpful_base = dataset["train"].filter(lambda x: x["dataset"] == "helpful_base")
    random.seed(SEED)
    indices = random.sample(range(len(helpful_base)), NUM_SAMPLES)
    samples = helpful_base.select(indices)


# ── Step 2: Load both models locally ─────────────────────────────────────────
def load_models(progress=gr.Progress()):
    global base_model, base_tokenizer, dpo_model, dpo_tokenizer

    progress(0.05, desc="Loading AlpacaEval samples...")
    load_alpaca_samples()

    progress(0.1, desc="Loading base tokenizer...")
    base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if base_tokenizer.pad_token is None:
        base_tokenizer.pad_token = base_tokenizer.eos_token

    progress(0.3, desc="Loading base model (this may take a minute)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=DTYPE,
        device_map=DEVICE
    )
    base_model.eval()

    progress(0.6, desc="Loading DPO tokenizer...")
    dpo_tokenizer = AutoTokenizer.from_pretrained(DPO_MODEL_ID)
    if dpo_tokenizer.pad_token is None:
        dpo_tokenizer.pad_token = dpo_tokenizer.eos_token

    progress(0.8, desc="Loading DPO model (this may take a minute)...")
    dpo_model = AutoModelForCausalLM.from_pretrained(
        DPO_MODEL_ID,
        dtype=DTYPE,
        device_map=DEVICE
    )
    dpo_model.eval()

    progress(1.0, desc="Done!")
    return f"✅ Both models loaded on {DEVICE.upper()}. Ready to evaluate."


# ── Step 3: Generate response locally ────────────────────────────────────────
def generate_response(model, tokenizer, instruction):
    messages = [{"role": "user", "content": instruction}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ── Step 4: Judge with Groq ───────────────────────────────────────────────────
def judge_responses(instruction, base_answer, dpo_answer, groq_client):
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        instruction=instruction,
        base_model_answer=base_answer,
        dpo_model_answer=dpo_answer
    )
    for attempt in range(5):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            verdict = response.choices[0].message.content.strip()
            print(f"Raw verdict: {repr(verdict)}")
            v = verdict.lower().strip().strip(string.punctuation)
            if "model b" in v or v == "b":
                return "Model B"
            elif "model a" in v or v == "a":
                return "Model A"
            elif "tie" in v:
                return "Tie"
            else:
                print(f"Unparseable verdict: {repr(verdict)}, defaulting to Tie")
                return "Tie"
        except Exception as e:
            wait = 10 * (attempt + 1)
            print(f"Groq error (attempt {attempt+1}/5): {e}. Retrying in {wait}s...")
            time.sleep(wait)
    return "Tie"


# ── Step 5: Win rate ──────────────────────────────────────────────────────────
def calculate_win_rate(results_df):
    total    = len(results_df)
    b_wins   = (results_df["Winner (Judge)"] == "Model B").sum()
    a_wins   = (results_df["Winner (Judge)"] == "Model A").sum()
    ties     = (results_df["Winner (Judge)"] == "Tie").sum()
    win_rate = (b_wins + 0.5 * ties) / total * 100
    return a_wins, b_wins, ties, win_rate


# ── Main evaluation pipeline ──────────────────────────────────────────────────
def run_evaluation(groq_api_key, progress=gr.Progress()):
    if base_model is None or dpo_model is None:
        return None, None, "❌ Please load the models first (Step 1)."

    if not groq_api_key.strip():
        return None, None, "❌ Please enter your Groq API key."

    groq_client = Groq(api_key=groq_api_key.strip())

    records = []
    for idx in range(NUM_SAMPLES):
        instruction = samples[idx]["instruction"]
        short_instr = instruction[:60] + "..." if len(instruction) > 60 else instruction

        progress(idx / NUM_SAMPLES, desc=f"Sample {idx+1}/{NUM_SAMPLES} — generating responses...")

        try:
            base_ans = generate_response(base_model, base_tokenizer, instruction)
        except Exception as e:
            base_ans = f"[Error: {e}]"

        try:
            dpo_ans = generate_response(dpo_model, dpo_tokenizer, instruction)
        except Exception as e:
            dpo_ans = f"[Error: {e}]"

        progress((idx + 0.7) / NUM_SAMPLES, desc=f"Sample {idx+1}/{NUM_SAMPLES} — judging with Groq...")

        winner = judge_responses(instruction, base_ans, dpo_ans, groq_client)

        records.append({
            "Sample ID":               idx + 1,
            "Instruction (Truncated)": short_instr,
            "Instruction (Full)":      instruction,
            "Base Model Answer":       base_ans,
            "DPO Model Answer":        dpo_ans,
            "Winner (Judge)":          winner
        })

    progress(1.0, desc="Evaluation complete!")

    results_df                     = pd.DataFrame(records)
    a_wins, b_wins, ties, win_rate = calculate_win_rate(results_df)

    summary = (
        f"### 📊 Evaluation Results\n"
        f"- **Total samples evaluated:** {NUM_SAMPLES}\n"
        f"- **Model A (Base) wins:** {a_wins}\n"
        f"- **Model B (DPO) wins:** {b_wins}\n"
        f"- **Ties:** {ties}\n"
        f"- **DPO Model Win Rate:** `{win_rate:.1f}%`\n\n"
        f"**Formula:** ({b_wins} + 0.5 × {ties}) / {NUM_SAMPLES} × 100 = **{win_rate:.1f}%**\n\n"
        + (
            "✅ DPO training **improved** the model — win rate above 50%!"
            if win_rate > 50
            else "❌ DPO training did **not** clearly improve the model on AlpacaEval."
        )
    )

    display_df = results_df[["Sample ID", "Instruction (Truncated)", "Winner (Judge)"]]
    return results_df, display_df, summary


# ── Gradio UI ─────────────────────────────────────────────────────────────────
def build_app():
    with gr.Blocks(title="A5 — LLM-as-a-Judge") as app:

        gr.Markdown(
            """
            # 🧑‍⚖️ Task 4 — LLM-as-a-Judge Evaluation
            **AT82.05 NLP — Assignment 5**

            Compares the **Base Model** vs your **DPO fine-tuned model** on 15 AlpacaEval
            prompts, using **Groq (llama-3.3-70b)** as the automatic judge.

            - Groq key: https://console.groq.com
            """
        )

        # ── Step 1: Load models ───────────────────────────────────────────────
        gr.Markdown("### Step 1 — Load Models")
        gr.Markdown(
            f"- **Base model:** `{BASE_MODEL_ID}`\n"
            f"- **DPO model:**  `{DPO_MODEL_ID}`\n"
            f"- **Device:** `{DEVICE.upper()}`"
        )
        load_btn    = gr.Button("Load Both Models", variant="primary")
        load_status = gr.Textbox(label="Status", interactive=False)

        load_btn.click(fn=load_models, outputs=load_status)

        gr.Markdown("---")

        # ── Step 2: Run evaluation ────────────────────────────────────────────
        gr.Markdown("### Step 2 — Run Evaluation (Judge: Groq llama-3.3-70b)")
        groq_key = gr.Textbox(
            label="Groq API Key",
            placeholder="gsk_...",
            type="password"
        )
        eval_btn = gr.Button("▶ Run LLM-as-a-Judge Evaluation", variant="primary")

        gr.Markdown("---")

        # ── Results ───────────────────────────────────────────────────────────
        gr.Markdown("### Results")
        summary_md  = gr.Markdown()
        results_tbl = gr.Dataframe(
            headers=["Sample ID", "Instruction (Truncated)", "Winner (Judge)"],
            label="Evaluation Results Table",
            interactive=False
        )

        gr.Markdown("---")

        # ── Sample inspector ──────────────────────────────────────────────────
        gr.Markdown("### 🔍 Inspect Individual Samples")
        sample_dd = gr.Dropdown(
            choices=list(range(1, NUM_SAMPLES + 1)),
            label="Select Sample ID",
            value=1
        )
        with gr.Row():
            instr_box  = gr.Textbox(label="Instruction",    lines=3, interactive=False)
            winner_box = gr.Textbox(label="Winner (Judge)", lines=1, interactive=False)
        with gr.Row():
            base_box = gr.Textbox(label="Model A — Base Model Answer", lines=6, interactive=False)
            dpo_box  = gr.Textbox(label="Model B — DPO Model Answer",  lines=6, interactive=False)

        full_results_state = gr.State()

        def show_sample(sample_id, full_results):
            if full_results is None:
                return "", "", "", ""
            row = full_results[full_results["Sample ID"] == sample_id].iloc[0]
            return (
                row["Instruction (Full)"],
                row["Winner (Judge)"],
                row["Base Model Answer"],
                row["DPO Model Answer"]
            )

        def run_and_show(groq_api_key):
            full, display, summary = run_evaluation(groq_api_key)
            ins, win, base, dpo = show_sample(1, full) if full is not None else ("", "", "", "")
            return full, display, summary, ins, win, base, dpo

        eval_btn.click(
            fn=run_and_show,
            inputs=[groq_key],
            outputs=[full_results_state, results_tbl, summary_md,
                     instr_box, winner_box, base_box, dpo_box]
        )

        sample_dd.change(
            fn=show_sample,
            inputs=[sample_dd, full_results_state],
            outputs=[instr_box, winner_box, base_box, dpo_box]
        )

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(share=True, server_port=7860, theme=gr.themes.Soft())