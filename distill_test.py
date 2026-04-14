"""Distillation test: can we extract knowledge from the LLM?

No graph. No spread. No bigrams. Just:
1. Give the LLM a statement prefix
2. Get its top-1 next token
3. Check if it's the right answer

If this doesn't work, the graph can't help.
If this works, we know the input format is right.

Run: python experiment_distill.py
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
    print(f"  Loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)")
    print()

    # Statement → expected first token
    tests = [
        # Geography
        ("The capital of France is", "paris"),
        ("The capital of Germany is", "berlin"),
        ("The capital of Japan is", "tokyo"),
        ("The tallest mountain is", "mount"),
        ("The largest ocean is the", "pacific"),
        # Math
        ("A triangle has", "three"),
        ("A square has four", "sides"),
        ("Pi is approximately equal to", "3"),
        # Science
        ("Water is made of", "hydrogen"),
        ("The Earth orbits", "the"),
        ("The speed of light is", "approximately"),
        # Literature
        ("Shakespeare wrote", "many"),
        ("Homer wrote the Iliad and the", "odyssey"),
        # History
        ("World War II ended in", "1945"),
        ("The first moon landing was in", "1969"),
        # Biology
        ("The human heart has", "four"),
        ("Mammals are warm", "-"),
        # Chemistry
        ("Hydrogen is the lightest", "element"),
        ("Gold has the chemical symbol", "au"),
        ("Water freezes at", "0"),
        # Astronomy
        ("The Sun is a", "star"),
        ("Mars is called the red", "planet"),
        ("Jupiter is the largest", "planet"),
        # Technology
        ("The internet was invented in", "the"),
        ("Binary code uses zeros and", "ones"),
        # Music
        ("Beethoven composed", "his"),
        ("Mozart was born in", "salzburg"),
        ("The Beatles were from", "liverpool"),
    ]

    print(f"Testing {len(tests)} statement completions")
    print(f"{'='*70}")
    correct = 0

    for prompt, expected in tests:
        input_ids = tokenizer.encode(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model(input_ids)
        logits = outputs.logits[0, -1, :]
        probs = torch.softmax(logits, dim=0)

        # Top 5
        top5_ids = probs.topk(5).indices
        top5 = []
        for tid in top5_ids:
            token = tokenizer.decode([tid.item()]).strip().lower()
            token = re.sub(r'\*+', '', token).strip()
            prob = probs[tid].item()
            top5.append((token, prob))

        got = top5[0][0] if top5 else "(none)"
        match = expected.lower() in got.lower() or got.lower() in expected.lower()
        if match:
            correct += 1

        mark = "PASS" if match else "FAIL"
        top5_str = ", ".join(f"{t}({p:.2f})" for t, p in top5)
        print(safe(f"  [{mark}] {prompt}"))
        print(safe(f"         expected={expected}  got={got}  [{top5_str}]"))

    print(f"\n{'='*70}")
    print(f"Result: {correct}/{len(tests)} ({100*correct//len(tests)}%)")

if __name__ == "__main__":
    main()
