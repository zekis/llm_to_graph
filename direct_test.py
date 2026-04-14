"""Direct extraction: can we get next-word predictions from weights alone?

Three approaches, no generation:

A. Embedding average: average two word embeddings, project through lm_head
B. Single forward pass: encode the bigram, read logits (what we just proved works at 82%)
C. Pure weight math: Q/K attention between embeddings (no forward pass at all)

Compare all three against the ground truth (forward pass).

Run: python experiment_direct.py
"""

import os
import sys
import re

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)

import torch

def safe(text):
    return (text or "").encode('ascii', 'replace').decode()

def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "Qwen/Qwen2.5-0.5B"
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16)
    model.eval()

    # Get components
    embed_matrix = None
    for name, param in model.named_parameters():
        if "embed_tokens" in name:
            embed_matrix = param.data.float()
            break
    lm_head = model.lm_head

    print(f"  embed: {embed_matrix.shape}")
    print(f"  lm_head: {lm_head.weight.shape}")
    print()

    tests = [
        ("The capital of France is", "paris"),
        ("The capital of Germany is", "berlin"),
        ("The Sun is a", "star"),
        ("Mars is called the red", "planet"),
        ("Gold has the chemical symbol", "au"),
        ("Shakespeare wrote", "many"),
        ("Homer wrote the Iliad and the", "odyssey"),
        ("The Beatles were from", "liverpool"),
        ("Binary code uses zeros and", "ones"),
        ("Hydrogen is the lightest", "element"),
        ("A triangle has", "sides"),
        ("Water is made of", "molecules"),
        ("Jupiter is the largest", "planet"),
        ("Beethoven composed", "his"),
    ]

    def get_top5(logits):
        probs = torch.softmax(logits, dim=0)
        top5_ids = probs.topk(5).indices
        results = []
        for tid in top5_ids:
            token = tokenizer.decode([tid.item()]).strip().lower()
            token = re.sub(r'\*+', '', token).strip()
            prob = probs[tid].item()
            results.append((token, prob))
        return results

    def get_token_ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # ---- Method A: embedding average -> lm_head ----
    print("Method A: avg(embed(words)) -> lm_head")
    print("-" * 70)
    a_correct = 0
    for prompt, expected in tests:
        ids = get_token_ids(prompt)
        vecs = embed_matrix[ids]
        avg_vec = vecs.mean(dim=0)
        logits = lm_head(avg_vec.half()).float()
        top5 = get_top5(logits)
        got = top5[0][0]
        match = expected.lower() in got.lower() or got.lower() in expected.lower()
        if match:
            a_correct += 1
        mark = "PASS" if match else "FAIL"
        print(safe(f"  [{mark}] {prompt:<40} exp={expected:<10} got={got}"))
    print(f"  Result: {a_correct}/{len(tests)} ({100*a_correct//len(tests)}%)\n")

    # ---- Method B: full forward pass (ground truth) ----
    print("Method B: full forward pass (ground truth)")
    print("-" * 70)
    b_correct = 0
    for prompt, expected in tests:
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model(input_ids)
        logits = outputs.logits[0, -1, :]
        top5 = get_top5(logits)
        got = top5[0][0]
        match = expected.lower() in got.lower() or got.lower() in expected.lower()
        if match:
            b_correct += 1
        mark = "PASS" if match else "FAIL"
        print(safe(f"  [{mark}] {prompt:<40} exp={expected:<10} got={got}"))
    print(f"  Result: {b_correct}/{len(tests)} ({100*b_correct//len(tests)}%)\n")

    # ---- Method C: last two token embeddings -> lm_head ----
    print("Method C: avg(embed(last_2_tokens)) -> lm_head")
    print("-" * 70)
    c_correct = 0
    for prompt, expected in tests:
        ids = get_token_ids(prompt)
        # Just the last 2 tokens
        last2 = ids[-2:]
        vecs = embed_matrix[last2]
        avg_vec = vecs.mean(dim=0)
        logits = lm_head(avg_vec.half()).float()
        top5 = get_top5(logits)
        got = top5[0][0]
        match = expected.lower() in got.lower() or got.lower() in expected.lower()
        if match:
            c_correct += 1
        mark = "PASS" if match else "FAIL"
        print(safe(f"  [{mark}] {prompt:<40} exp={expected:<10} got={got}"))
    print(f"  Result: {c_correct}/{len(tests)} ({100*c_correct//len(tests)}%)\n")

    # ---- Method D: last token embedding only -> lm_head ----
    print("Method D: embed(last_token) -> lm_head")
    print("-" * 70)
    d_correct = 0
    for prompt, expected in tests:
        ids = get_token_ids(prompt)
        last_vec = embed_matrix[ids[-1]]
        logits = lm_head(last_vec.half()).float()
        top5 = get_top5(logits)
        got = top5[0][0]
        match = expected.lower() in got.lower() or got.lower() in expected.lower()
        if match:
            d_correct += 1
        mark = "PASS" if match else "FAIL"
        print(safe(f"  [{mark}] {prompt:<40} exp={expected:<10} got={got}"))
    print(f"  Result: {d_correct}/{len(tests)} ({100*d_correct//len(tests)}%)\n")

    # ---- Summary ----
    print("=" * 70)
    print(f"  A (avg all embeddings -> lm_head):    {a_correct}/{len(tests)} ({100*a_correct//len(tests)}%)")
    print(f"  B (full forward pass):                {b_correct}/{len(tests)} ({100*b_correct//len(tests)}%)")
    print(f"  C (avg last 2 embeddings -> lm_head): {c_correct}/{len(tests)} ({100*c_correct//len(tests)}%)")
    print(f"  D (last embedding -> lm_head):        {d_correct}/{len(tests)} ({100*d_correct//len(tests)}%)")


if __name__ == "__main__":
    main()
