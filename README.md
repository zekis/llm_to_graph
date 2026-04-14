# LLM to Graph: Distilling Transformer Knowledge into a Pure Graph

Transfer an LLM's knowledge into a graph that can answer questions
without the LLM. One forward pass per fact. Graph runs forever after.

## The Idea

An LLM knows that "The capital of France is **paris**". That knowledge
lives in 24 layers of attention — you can't read it from the weights
directly (we proved this: embeddings alone = 7% accuracy).

But you can run one forward pass, read the output, and store it as
a graph edge. The graph then reproduces the LLM's answer from pure
traversal — no neural network needed at query time.

## How It Works

### 1. Extract: run a statement through the LLM

```
"The capital of France is" → LLM generates → "paris ."
```

### 2. Store: create n-gram edges from the full chain

```
the_capital_of → france
capital_of_france → is
of_france_is → paris     ← this is the knowledge
france_is_paris → .
```

N-grams from 2 to 6 words of context. Longest match wins at query time.

### 3. Query: walk the graph, no LLM needed

```
Input: "The capital of France is"
Fire: of_france_is (trigram from last 3 words)
Spread: of_france_is → paris (edge weight 0.25)
Answer: paris
```

### 4. Render: chain multiple steps for full sentences

```
"The Sun is" → a → star → in → the → milky → way → galaxy → .
```

The graph walks from n-gram to n-gram, producing the same token
sequence the LLM would have generated. 95% match on 20 prompts.

## Results

| Test | Result |
|------|--------|
| Replay (aligned statements, 200 questions) | 71% |
| Novel queries (via stem conversion) | 80% |
| Mind's eye render (20 prompts) | 95% |
| Persistence (save/load/query) | 76% |
| Self-seeding (graph grows unassisted) | +30% nodes |
| Pattern queries ("all capitals") | Works |
| Query speed | ~1ms (no LLM) |
| Alignment speed | ~0.9s per question |

### What we proved

- **Forward pass required**: embeddings alone = 7%, full forward pass = 100%
- **N-gram context prevents collision**: bigrams 60%, trigrams 68%, adaptive 71%
- **Statement format works, question format doesn't**: stem conversion bridges the gap (0% → 80%)
- **Self-seeding**: graph generates own prompts from vocabulary, grows 30% unassisted
- **Pattern queries**: "capital is" returns ALL capitals equally; "capital of france is" returns just paris
- **Architecture is stable at scale**: 200 questions, 7500+ nodes, no degradation

### The 30% miss

The remaining 30% replay miss comes from n-gram collisions — sequences where
even 6-word context isn't unique across topics. Solutions: longer n-grams,
embedding-based disambiguation, or more diverse phrasing per fact.

## Files

| File | What it does |
|------|-------------|
| `experiment.py` | Full stress test: align 200 questions, replay, novel queries, self-seeding, persistence |
| `distill_test.py` | Proves the LLM produces correct answers (82% top-1 accuracy on 28 statements) |
| `direct_test.py` | Proves knowledge is NOT in embeddings (7%) — forward pass required (100%) |

## Requirements

```
pip install torch transformers
```

Model: Qwen/Qwen2.5-0.5B (downloads automatically, ~1GB)

## Run

```bash
# Full stress test (takes ~5 minutes)
python experiment.py

# Quick distillation proof (30 seconds)
python distill_test.py

# Embedding vs forward pass comparison (30 seconds)
python direct_test.py
```

## Architecture

```
Statement prompt
    │
    ▼
LLM forward pass (one time)
    │
    ▼
Token chain: [the, capital, of, france, is, paris, .]
    │
    ▼
N-gram edges (2 to 6 words of context):
    of_france_is → paris (0.25)
    france_is → paris (0.50)
    is_paris → . (0.25)
    │
    ▼
Graph stored (SQLite, ~1ms lookup)
    │
    ▼
Query: fire last N words as n-gram key
    │
    ▼
Answer: highest-activation non-input node
```

The LLM is a one-time teacher. The graph is the permanent student.
Align once, query forever, keep learning through self-seeding.
