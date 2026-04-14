"""Stress test: adaptive n-grams (2 to 6), longest-first matching.

100 questions across 10 topics. All n-gram sizes stored per chain.
Render tries longest context first, falls back to shorter.

Run: python experiment_stress.py
"""

import os
import sys
import re
import json
import sqlite3
import time

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)

import torch
import numpy as np


# ---- Graph ----

class Node:
    def __init__(self, name):
        self.name = name
        self.edges = {}
        self.activation = 0.0

nodes = {}

def node(name):
    if name not in nodes:
        nodes[name] = Node(name)
    return nodes[name]

def spread(input_words, ticks=3):
    for n in nodes.values():
        n.activation = 0.0

    input_set = set(input_words)

    # Fire input words
    for w in input_words:
        if w in nodes:
            nodes[w].activation = 1.0

    # Fire longest matching n-gram from input words
    for n in range(min(MAX_N, len(input_words)), 1, -1):
        key = "_".join(input_words[-n:])
        if key in nodes:
            nodes[key].activation = 1.0
            break

    # Spread: only bigram->answer edges exist
    for _ in range(ticks):
        updates = {}
        for n in nodes.values():
            if n.activation < 0.01:
                continue
            for tgt, w in n.edges.items():
                updates[tgt] = updates.get(tgt, 0) + n.activation * w * 0.3
        for n in nodes.values():
            n.activation *= 0.9
        for tgt, inc in updates.items():
            if tgt in nodes:
                nodes[tgt].activation = min(1.0, nodes[tgt].activation + inc)

def read_top(input_words, top_k=5):
    skip = set(input_words)
    results = []
    for name, n in nodes.items():
        if name in skip or n.activation < 0.001:
            continue
        if '_' in name:  # bigram nodes are routing, not answers
            continue
        if not any(c.isalpha() for c in name):
            continue
        results.append((name, n.activation))
    results.sort(key=lambda x: -x[1])
    return results[:top_k]


# ---- LLM ----

_lm_head = None
_tokenizer = None

def load_model(model_name="Qwen/Qwen2.5-0.5B"):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    global _lm_head, _tokenizer
    print(f"Loading {model_name}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, output_hidden_states=True)
    model.eval()
    _lm_head = model.lm_head
    _tokenizer = tokenizer
    print(f"  Loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)")
    return tokenizer, model

def generate_with_hidden(prompt, tokenizer, model, max_tokens=15):
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    results = []
    for _ in range(max_tokens):
        with torch.no_grad():
            outputs = model(input_ids, output_hidden_states=True)
        hidden = outputs.hidden_states[-1][0, -1, :].float()
        logits = outputs.logits[0, -1, :]
        next_id = logits.argmax().unsqueeze(0).unsqueeze(0)
        token = tokenizer.decode(next_id[0]).strip().lower()
        token = re.sub(r'\*+', '', token).strip()
        if not token or token in ('$', '\\(', '\\)', '\\[', '\\]'):
            # Skip latex/math markup but keep numbers and words
            continue
        # Get projection probability
        probs = torch.softmax(logits, dim=0)
        proj_prob = probs[next_id[0, 0]].item()
        results.append((token, proj_prob))
        input_ids = torch.cat([input_ids, next_id], dim=1)
        if token in [".", "!", "?"]:
            break
    return results


# ---- Alignment: adaptive n-grams (2 to MAX_N) ----

MAX_N = 6

def align_question(question, tokenizer, model):
    """Generate full chain, store ALL n-gram sizes (2 to MAX_N)."""
    words = question.lower().split()
    for w in words:
        node(w)

    tokens = generate_with_hidden(question, tokenizer, model)
    chain = list(words) + [t for t, _ in tokens]

    for n in range(2, MAX_N + 1):
        for i in range(len(chain) - n):
            key = "_".join(chain[i:i+n])
            answer = chain[i+n] if i+n < len(chain) else None
            if answer:
                node(answer)
                cur = node(key).edges.get(answer, 0)
                node(key).edges[answer] = cur + 0.25

    return len(tokens)


def safe(text):
    return (text or "(none)").encode('ascii', 'replace').decode()


# ---- Questions ----

ALIGN_QUESTIONS = {
    "geography": [
        "The capital of France is",
        "The capital of Germany is",
        "The capital of Japan is",
        "The capital of Italy is",
        "The capital of Spain is",
        "The largest ocean is the",
        "The longest river in the world is",
        "The tallest mountain is",
        "Australia is a continent and a",
        "The Amazon rainforest is in",
        "The Sahara desert is in",
        "Europe is a continent with",
        "Africa is the second largest",
        "The Great Wall of China is",
        "The Nile River flows through",
        "Antarctica is the coldest",
        "India is a country in",
        "Brazil is the largest country in",
        "The Pacific Ocean is",
        "Iceland is an island nation",
    ],
    "math": [
        "A triangle has",
        "A square has four",
        "A circle is defined by its",
        "Pi is approximately equal to",
        "The Pythagorean theorem states",
        "An equilateral triangle has three",
        "The area of a rectangle is",
        "A right angle measures",
        "The sum of angles in a triangle is",
        "Zero is a",
        "A prime number is only divisible by",
        "The square root of 144 is",
        "Algebra uses variables to represent",
        "Geometry is the study of",
        "Calculus was invented by",
        "A fraction represents a",
        "Multiplication is repeated",
        "An even number is divisible by",
        "The circumference of a circle is",
        "A polygon is a shape with",
    ],
    "science": [
        "Water is made of",
        "The Earth orbits",
        "The speed of light is",
        "Gravity is a fundamental",
        "An atom consists of",
        "Photosynthesis converts sunlight into",
        "DNA contains genetic",
        "The periodic table organizes",
        "Newton discovered",
        "Einstein developed the theory of",
        "Sound travels through",
        "Temperature is measured in",
        "A magnet has two",
        "Energy cannot be created or",
        "The boiling point of water is",
        "Friction is a force that",
        "Light travels in",
        "An electron has a negative",
        "The atmosphere is composed mainly of",
        "Fossils are preserved remains of",
    ],
    "literature": [
        "Shakespeare wrote",
        "Homer wrote the Iliad and the",
        "Charles Dickens wrote",
        "The novel 1984 was written by",
        "Romeo and Juliet is a",
        "A haiku has",
        "Poetry uses rhythm and",
        "Mark Twain wrote",
        "Jane Austen wrote",
        "A sonnet has fourteen",
        "Tolstoy wrote War and",
        "The Great Gatsby was written by",
        "A novel is a long work of",
        "Edgar Allan Poe is known for",
        "The Odyssey is an ancient Greek",
        "A metaphor compares two things",
        "Virginia Woolf was a",
        "Hemingway won the Nobel Prize in",
        "A biography tells the story of",
        "Fairy tales often begin with",
    ],
    "history": [
        "World War II ended in",
        "The Roman Empire fell in",
        "The first moon landing was in",
        "Christopher Columbus sailed in",
        "The French Revolution began in",
        "Ancient Egypt built the",
        "The Industrial Revolution started in",
        "Alexander the Great conquered",
        "The Renaissance began in",
        "The Berlin Wall fell in",
        "The Declaration of Independence was signed in",
        "Cleopatra was the last ruler of",
        "The printing press was invented by",
        "World War I started in",
        "The Cold War was between",
        "The Magna Carta was signed in",
        "Napoleon was exiled to",
        "The Bronze Age came before the",
        "Democracy originated in ancient",
        "The Silk Road connected",
    ],
    "biology": [
        "The human heart has",
        "Mammals are warm",
        "Plants produce oxygen through",
        "The brain contains billions of",
        "Cells are the basic unit of",
        "Blood carries oxygen to",
        "Dinosaurs went extinct",
        "Evolution is driven by natural",
        "Bacteria are single",
        "The human body has",
        "A virus needs a host cell to",
        "The skeleton provides structure and",
        "Photosynthesis takes place in the",
        "Genes are made of",
        "The immune system protects against",
        "Mitosis is the process of cell",
        "Respiration converts glucose into",
        "An ecosystem is a community of",
        "The largest organ in the human body is",
        "Amphibians can live on land and in",
    ],
    "chemistry": [
        "Hydrogen is the lightest",
        "Gold has the chemical symbol",
        "Carbon dioxide is made of",
        "Oxygen is essential for",
        "The pH scale measures",
        "Iron rusts when exposed to",
        "Salt is composed of sodium and",
        "Acids have a pH below",
        "Water freezes at",
        "Diamonds are made of",
        "Helium is the second lightest",
        "A molecule is made up of",
        "Chemical reactions involve the rearrangement of",
        "The noble gases are chemically",
        "An ion is an atom with a",
        "Copper is a good conductor of",
        "Methane is the simplest",
        "The atomic number represents the number of",
        "Nitrogen makes up about 78 percent of",
        "A catalyst speeds up a chemical reaction",
    ],
    "astronomy": [
        "The Sun is a",
        "Mars is called the red",
        "Jupiter is the largest",
        "The Milky Way is a",
        "A light year measures",
        "Black holes have extreme",
        "The Moon causes ocean",
        "Venus is the hottest",
        "Saturn has prominent",
        "Mercury is the closest planet to",
        "A comet has a tail made of",
        "Pluto was reclassified as a",
        "The Big Bang theory explains",
        "A constellation is a group of",
        "Neptune is the farthest planet from",
        "A supernova is the explosion of",
        "Asteroids are rocky objects that orbit",
        "The International Space Station orbits",
        "Galileo was the first to observe",
        "A nebula is a cloud of",
    ],
    "technology": [
        "The internet was invented in",
        "A computer processor executes",
        "Artificial intelligence simulates",
        "The first telephone was invented by",
        "Electricity flows through",
        "A programming language is used to",
        "The World Wide Web was created by",
        "Transistors are used in",
        "Binary code uses zeros and",
        "A database stores",
        "Wi-Fi uses radio waves to",
        "A smartphone combines a phone with a",
        "Cloud computing allows data to be stored",
        "An algorithm is a set of",
        "Encryption protects data by",
        "A robot is a machine that can",
        "Solar panels convert sunlight into",
        "The first computer was called",
        "Bluetooth is a wireless technology for",
        "Machine learning trains computers to",
    ],
    "music": [
        "Beethoven composed",
        "A piano has",
        "Mozart was born in",
        "An orchestra contains",
        "Music is organized",
        "A guitar has",
        "Jazz originated in",
        "A symphony typically has",
        "The Beatles were from",
        "Rhythm is the pattern of",
        "A violin is played with a",
        "Opera combines music with",
        "A chord is three or more notes played",
        "The blues originated in the",
        "A tempo marking indicates the",
        "A conductor leads an",
        "Hip hop emerged in",
        "A melody is a sequence of",
        "Bach composed during the",
        "A drum produces sound by",
    ],
}

# Novel questions paired with their statement stems
NOVEL_QUESTIONS = [
    ("What is the capital of France", "The capital of France is", "paris"),
    ("How many sides does a triangle have", "A triangle has", "sides"),
    ("What is water made of", "Water is made of", "molecules"),
    ("What did Shakespeare write", "Shakespeare wrote", "many"),
    ("When did World War II end", "World War II ended in", "1945"),
    ("What is the largest planet", "Jupiter is the largest", "planet"),
    ("What is the chemical symbol for gold", "Gold has the chemical symbol", "au"),
    ("Who invented the telephone", "The first telephone was invented by", "alexander"),
    ("Where were the Beatles from", "The Beatles were from", "liverpool"),
    ("What does DNA contain", "DNA contains genetic", "information"),
    ("What is the tallest mountain", "The tallest mountain is", "mount"),
    ("Who wrote 1984", "The novel 1984 was written by", "george"),
    ("What is pi approximately", "Pi is approximately equal to", "3"),
    ("Where did jazz originate", "Jazz originated in", "the"),
    ("What is the Sun", "The Sun is a", "star"),
]


# ---- Main ----

def main():
    print("STRESS TEST: Trigram + bigram fallback")
    print("=" * 70)

    tokenizer, model = load_model()

    # Phase 1: Align
    print(f"\nPhase 1: Align 100 questions")
    print("-" * 70)
    t0 = time.time()
    total_tokens = 0
    for topic, questions in ALIGN_QUESTIONS.items():
        topic_tokens = 0
        for q in questions:
            n = align_question(q, tokenizer, model)
            topic_tokens += n
        total_tokens += topic_tokens
        print(f"  {topic:<15} {len(questions)} questions, {topic_tokens} tokens")

    n_nodes = len(nodes)
    n_edges = sum(len(n.edges) for n in nodes.values())
    ngram_counts = {}
    for name in nodes:
        n = name.count('_')
        if n > 0:
            ngram_counts[n+1] = ngram_counts.get(n+1, 0) + 1
    ngram_str = ", ".join(f"{v}x{k}g" for k, v in sorted(ngram_counts.items()))
    print(f"\n  Total: {n_nodes} nodes ({ngram_str}), "
          f"{n_edges} edges, {total_tokens} tokens ({time.time()-t0:.0f}s)")

    # Phase 2: Replay
    print(f"\nPhase 2: Replay (no LLM)")
    print("-" * 70)
    t0 = time.time()
    total_match = 0
    total_steps = 0

    for topic, questions in ALIGN_QUESTIONS.items():
        t_match = 0
        t_steps = 0
        for qi, q in enumerate(questions):
            tokens = generate_with_hidden(q, tokenizer, model)
            words = q.lower().split()
            context = list(words)
            show = (qi == 0)
            if show:
                print(safe(f"  [{topic}] {q}"))
            for token, _ in tokens:
                spread(context, ticks=3)
                top = read_top(context, top_k=3)
                brain_word = top[0][0] if top else None
                t_steps += 1
                if brain_word == token:
                    t_match += 1
                    mark = "="
                else:
                    mark = "x"
                if show:
                    top_str = ", ".join(f"{n}({s:.3f})" for n, s in top[:5])
                    # Also show where the expected answer ranks
                    all_results = [(name, nd.activation) for name, nd in nodes.items()
                                   if name not in set(context) and '_' not in name
                                   and any(c.isalpha() for c in name) and nd.activation > 0.001]
                    all_results.sort(key=lambda x: -x[1])
                    token_rank = next((i for i, (n, _) in enumerate(all_results) if n == token), -1)
                    print(safe(f"    {mark} llm={token:<12} brain={brain_word or '(none)':<12} rank={token_rank} [{top_str}]"))
                context.append(token)
        pct = t_match / max(t_steps, 1)
        total_match += t_match
        total_steps += t_steps
        print(f"  {topic:<15} {t_match}/{t_steps} = {pct:.0%}")

    overall = total_match / max(total_steps, 1)
    print(f"\n  Overall: {total_match}/{total_steps} = {overall:.0%} ({time.time()-t0:.0f}s)")

    # Phase 3: Save + Load
    print(f"\nPhase 3: Save -> clear -> load -> query")
    print("-" * 70)
    db_path = "memory/stress_test.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("CREATE TABLE nodes (name TEXT PRIMARY KEY, edges TEXT)")
    for name, n in nodes.items():
        c.execute("INSERT OR REPLACE INTO nodes VALUES (?, ?)",
                  (name, json.dumps(n.edges)))
    conn.commit()
    conn.close()
    print(f"  Saved {len(nodes)} nodes")

    nodes.clear()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT name, edges FROM nodes")
    for name, edges_json in c.fetchall():
        n = node(name)
        n.edges = json.loads(edges_json) if edges_json else {}
    conn.close()
    print(f"  Loaded {len(nodes)} nodes")

    # Spot check after load
    spot = ["The capital of France is", "Shakespeare wrote",
            "Water is made of", "The Sun is a", "Beethoven composed"]
    p_match = 0
    p_total = 0
    for q in spot:
        tokens = generate_with_hidden(q, tokenizer, model)
        words = q.lower().split()
        context = list(words)
        for token, _ in tokens:
            spread(context, ticks=3)
            top = read_top(context, top_k=1)
            brain_word = top[0][0] if top else None
            p_total += 1
            if brain_word == token:
                p_match += 1
            context.append(token)
    print(f"  Post-load: {p_match}/{p_total} = {p_match/max(p_total,1):.0%}")

    # Phase 4: Novel questions — query using statement stem
    print(f"\nPhase 4: Novel questions via stem conversion (graph only)")
    print("-" * 70)
    novel_hit = 0
    for question, stem, expected in NOVEL_QUESTIONS:
        # Render from the STEM, not the question
        words = stem.lower().split()
        output = []
        ctx = list(words)
        for step in range(10):
            best = None
            for n in range(min(MAX_N, len(ctx)), 1, -1):
                key = "_".join(ctx[-n:])
                ng_node = nodes.get(key)
                if ng_node and ng_node.edges:
                    best = max(ng_node.edges, key=ng_node.edges.get)
                    break
            if not best:
                break
            output.append(best)
            ctx.append(best)
            if best in '.!?':
                break

        out_text = " ".join(output).lower()
        hit = expected in out_text
        if hit:
            novel_hit += 1
        mark = "HIT " if hit else "MISS"
        print(safe(f"  [{mark}] {question}"))
        print(safe(f"         stem: {stem}"))
        print(safe(f"         got:  {out_text}"))
        print(safe(f"         exp:  {expected}"))
        print()

    print(f"  Novel: {novel_hit}/{len(NOVEL_QUESTIONS)} = "
          f"{novel_hit/max(len(NOVEL_QUESTIONS),1):.0%}")

    # Phase 5: Self-seeding — graph generates its own prompts
    print(f"\nPhase 5: Self-seeding (graph teaches itself)")
    print("-" * 70)

    # Collect all content words (not n-gram nodes, not punctuation)
    content_words = [name for name, n in nodes.items()
                     if '_' not in name
                     and any(c.isalpha() for c in name)
                     and len(name) > 2]
    print(f"  Content words available: {len(content_words)}")

    # Strategy 1: Find BROKEN chains — n-grams that have no outgoing edges
    # These are dead ends in the graph where knowledge stops
    dead_ends = []
    for name, n in nodes.items():
        if '_' not in name:
            continue
        if not n.edges:
            # This n-gram exists but leads nowhere
            parts = name.split('_')
            dead_ends.append((' '.join(parts), name))

    # Strategy 2: Find WEAK chains — n-grams where top two candidates
    # are close in weight (ambiguous, needs reinforcement)
    weak_chains = []
    for name, n in nodes.items():
        if '_' not in name or len(n.edges) < 2:
            continue
        sorted_edges = sorted(n.edges.values(), reverse=True)
        if len(sorted_edges) >= 2:
            gap = sorted_edges[0] - sorted_edges[1]
            if gap < 0.1:  # top two are close — ambiguous
                parts = name.split('_')
                weak_chains.append((' '.join(parts), name, gap))

    weak_chains.sort(key=lambda x: x[2])  # most ambiguous first

    print(f"  Dead ends (no outgoing edge): {len(dead_ends)}")
    print(f"  Weak chains (ambiguous): {len(weak_chains)}")

    # Generate prompts from weak chains — rephrase them to reinforce
    self_prompts = []

    # From weak chains: use the n-gram text as a prompt stem
    for text, name, gap in weak_chains[:30]:
        self_prompts.append(text)

    # From dead ends: extend them to get the LLM to continue
    for text, name in dead_ends[:20]:
        self_prompts.append(text)

    # Dedupe against already-aligned prompts
    seen_prompts = set(q.lower() for qs in ALIGN_QUESTIONS.values() for q in qs)
    self_prompts = [p for p in self_prompts if p.lower() not in seen_prompts]

    print(f"  Generated {len(self_prompts)} reinforcement prompts")
    if weak_chains[:5]:
        print(f"  Top 5 weakest chains:")
        for text, name, gap in weak_chains[:5]:
            edges = nodes[name].edges
            top2 = sorted(edges.items(), key=lambda x: -x[1])[:2]
            print(safe(f"    {text:<30} gap={gap:.3f}  {top2[0][0]}({top2[0][1]:.2f}) vs {top2[1][0]}({top2[1][1]:.2f})"))

    # Align self-generated prompts
    before_nodes = len(nodes)
    before_edges = sum(len(n.edges) for n in nodes.values())
    t0 = time.time()

    new_tokens = 0
    for i, p in enumerate(self_prompts[:100]):  # cap at 100
        n = align_question(p, tokenizer, model)
        new_tokens += n
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{min(len(self_prompts), 100)} aligned...")

    after_nodes = len(nodes)
    after_edges = sum(len(n.edges) for n in nodes.values())
    print(f"  Self-aligned: {min(len(self_prompts), 100)} prompts, "
          f"{new_tokens} tokens ({time.time()-t0:.0f}s)")
    print(f"  Graph grew: {before_nodes} -> {after_nodes} nodes, "
          f"{before_edges} -> {after_edges} edges")

    # Phase 6: Re-test replay after self-seeding
    print(f"\nPhase 6: Replay after self-seeding")
    print("-" * 70)
    total_match2 = 0
    total_steps2 = 0
    for topic, questions in ALIGN_QUESTIONS.items():
        t_match = 0
        t_steps = 0
        for q in questions:
            tokens = generate_with_hidden(q, tokenizer, model)
            words = q.lower().split()
            context = list(words)
            for token, _ in tokens:
                spread(context, ticks=3)
                top = read_top(context, top_k=1)
                brain_word = top[0][0] if top else None
                t_steps += 1
                if brain_word == token:
                    t_match += 1
                context.append(token)
        total_match2 += t_match
        total_steps2 += t_steps
        pct = t_match / max(t_steps, 1)
        print(f"  {topic:<15} {t_match}/{t_steps} = {pct:.0%}")

    overall2 = total_match2 / max(total_steps2, 1)
    print(f"\n  After self-seeding: {total_match2}/{total_steps2} = {overall2:.0%}")
    print(f"  Before self-seeding: {overall:.0%}")
    print(f"  Delta: {overall2 - overall:+.0%}")

    # Phase 7: Novel questions after self-seeding
    print(f"\nPhase 7: Novel questions after self-seeding")
    print("-" * 70)
    novel_hit2 = 0
    for question, stem, expected in NOVEL_QUESTIONS:
        words = stem.lower().split()
        ctx = list(words)
        output = []
        for step in range(10):
            best = None
            for n in range(min(MAX_N, len(ctx)), 1, -1):
                key = "_".join(ctx[-n:])
                ng_node = nodes.get(key)
                if ng_node and ng_node.edges:
                    best = max(ng_node.edges, key=ng_node.edges.get)
                    break
            if not best:
                break
            output.append(best)
            ctx.append(best)
            if best in '.!?':
                break
        out_text = " ".join(output).lower()
        hit = expected in out_text
        if hit:
            novel_hit2 += 1
        mark = "HIT " if hit else "MISS"
        print(safe(f"  [{mark}] {question:<40} -> {out_text[:40]}"))

    print(f"\n  Novel after self-seeding: {novel_hit2}/{len(NOVEL_QUESTIONS)} = "
          f"{novel_hit2/max(len(NOVEL_QUESTIONS),1):.0%}")
    print(f"  Novel before self-seeding: {novel_hit}/{len(NOVEL_QUESTIONS)} = "
          f"{novel_hit/max(len(NOVEL_QUESTIONS),1):.0%}")

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    n_nodes_final = len(nodes)
    n_edges_final = sum(len(n.edges) for n in nodes.values())
    n_bigrams_final = sum(1 for name in nodes if '_' in name)
    print(f"  Graph: {n_nodes_final} nodes ({n_bigrams_final} bigrams), {n_edges_final} edges")
    print(f"  Replay: {overall:.0%}")
    print(f"  Persistence: {p_match}/{p_total} = {p_match/max(p_total,1):.0%}")
    print(f"  Novel (via stem): {novel_hit}/{len(NOVEL_QUESTIONS)} = "
          f"{novel_hit/max(len(NOVEL_QUESTIONS),1):.0%}")

    if os.path.exists(db_path):
        os.remove(db_path)


if __name__ == "__main__":
    main()
