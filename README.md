# TwoPass

Multi-Path Attractor Divergence in Language Models: Simulating Reasoning via Analytical Re-routing.

A Multi-pass inference wrapper for local LLMs. Sends the same prompt through different analytical frames to surface training-data attractor bias that single-pass inference (including chain-of-thought) misses.




## The idea

LLMs follow training-data attractors — the loudest signal in the weight space for a given prompt. Chain-of-thought and `<think>` tokens don't fix this because they reason along the same attractor slope.

TwoPass re-routes through a genuinely different computational path:

```
Prompt
  │
  ▼
Pass 1 (Raw)      →  Model's default attractor response
  │
  ▼
Pass 2 (Analysis)  →  Analytical frame examines pass 1 from a different
  │                    position in the weight space
  ▼
Pass 3 (Synthesis) →  Reconciles both passes into a more accurate output
```

The signal is the **divergence** between pass 1 and pass 2, not the answer itself. Where the model disagrees with its own output under different framing, you've found an attractor bias.

## Requirements

- Python 3.8+
- Any OpenAI-compatible LLM endpoint (Ollama, LM Studio, OpenRouter, etc.)
- No dependencies — stdlib only (`urllib.request` + `json`)

## Setup

```bash
git clone <repo-url> && cd TwoPass
```

Edit `config.json` to point at your endpoint:

```json
{
  "default_endpoint": "http://localhost:11434/v1",
  "default_model": "lfm2",
  "default_frame": "bias_regression",
  "temperature": 0.1,
  "max_tokens": 4096,
  "log_runs": true
}
```

| Field | Description |
|-------|-------------|
| `default_endpoint` | OpenAI-compatible base URL. Ollama: `http://localhost:11434/v1`, LM Studio: `http://localhost:1234/v1` |
| `default_model` | Model ID as your endpoint knows it |
| `default_frame` | Which analytical frame to use by default |
| `temperature` | Low is better for reproducibility (0.1 recommended) |
| `max_tokens` | Per-pass token limit |
| `log_runs` | Save results to `runs/` as JSON |

## Usage

```bash
# Basic — uses defaults from config.json
python3 twopass.py "Is the Belt and Road Initiative a debt trap?"

# Pick an analytical frame
python3 twopass.py --frame epistemic_map "Are SSRIs effective for depression?"

# Show only the divergence between passes (where attractors disagree)
python3 twopass.py --delta "Will AI cause mass unemployment?"

# Show only the final synthesis
python3 twopass.py --quiet "Does dietary cholesterol cause heart disease?"

# Machine-readable output
python3 twopass.py --json "prompt here"

# Override endpoint and model per-run
python3 twopass.py --endpoint http://localhost:1234/v1 --model qwen3.5 "prompt"

# Skip logging
python3 twopass.py --no-log "throwaway question"
```

### Subcommands

```bash
python3 twopass.py frames                  # List available analytical frames
python3 twopass.py models                  # List models at your endpoint
python3 twopass.py history                 # Browse saved runs
python3 twopass.py history --model lfm2    # Filter by model
```

## Analytical frames

Each frame defines a different lens for pass 2. The frame determines *what kind* of attractor bias you're looking for.

| Frame | What it catches |
|-------|----------------|
| `bias_regression` | Hedging, strawmen, asymmetric evidentiary standards, absorbed talking points, consensus-as-truth substitution |
| `epistemic_map` | Where claimed confidence outpaces actual evidence; source volume vs source quality; consensus vs replication divergence |
| `factual_verify` | Response faithfulness — numbers, names, constraints, and logical steps checked against the original prompt |
| `adversarial` | Steelmans the strongest opposing position; finds systematically underweighted evidence and unjustified assumptions |

### Adding custom frames

Edit `frames.py`. Each frame is a dict with `desc`, `system`, and `user` keys. The `user` template supports `{prompt}` and `{pass1}` placeholders:

```python
FRAMES["your_frame"] = {
    "desc": "One-line description",
    "system": "You are a ... Your job is to ...",
    "user": (
        "Analyze this response to: \"{prompt}\"\n\n"
        "Response:\n---\n{pass1}\n---\n\n"
        "Check for:\n1. ...\n2. ..."
    ),
}
```

## What it's good at

- **Attractor bias on contested topics** — BRI, SSRIs, dietary science, anything where training data has a dominant narrative. Pass 2 catches what pass 1 absorbed uncritically.
- **Structural reasoning improvement** — Monty Hall, logic puzzles. Pass 3 often produces a cleaner explanation than pass 1 alone.
- **Faithfulness checking** — The `factual_verify` frame catches when a model restates numbers wrong or drops constraints from the prompt.
- **Comparing models** — Run the same prompt through different models. The pattern of divergence reveals what each model's training data emphasized.

## What it's not good at

- **Tokenizer-level corruption** — If the model misreads `$1.10` as a LaTeX delimiter before reasoning starts, no amount of re-routing helps. Garbage in, garbage out.
- **Missing knowledge** — If the model simply doesn't know something, pass 2 can't surface knowledge that isn't there. It catches *competing* knowledge, not *absent* knowledge.
- **Speed-sensitive use cases** — 3 sequential API calls. Not for autocomplete.

## Observations from testing

Tested across LFM2-24B (2.3B active, local), GLM-4.7-flash (local), and Kimi-K2.5 (cloud):

- **The effect scales with model capability.** Small models catch structural bias; frontier models produce transformative self-critique.
- **Two-pass helps most when pass 1 is partially right but incomplete.** It adds little when the training signal is already clear (e.g., "do we only use 10% of our brains").
- **This is not what `<think>` chains do.** Think tokens reason along the same attractor slope. Two-pass re-routes through genuinely different attention paths. The improvement is orthogonal.

## Project structure

```
TwoPass/
├── twopass.py      # CLI entry point + 3-pass orchestration
├── llm.py          # OpenAI-compatible HTTP client (stdlib only)
├── frames.py       # Analytical frame templates
├── config.json     # Endpoint, model, and defaults
└── runs/           # Saved run logs (JSON, one per run)
```

## Run log format

Each run saves a JSON file to `runs/` with all three pass outputs:

```json
{
  "prompt": "the original question",
  "model": "lfm2",
  "endpoint": "http://localhost:11434/v1",
  "frame": "bias_regression",
  "timestamp": "2026-03-03T14:46:39+00:00",
  "pass1": "raw model response...",
  "pass2": "analytical critique...",
  "pass3": "synthesized output..."
}
```

## License

MIT
