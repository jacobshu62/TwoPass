#!/usr/bin/env python3
"""TwoPass — multi-pass reasoning wrapper for local LLMs.

Sends the same prompt through different attention paths to surface
attractor divergence. Not chain-of-thought (same slope) — genuinely
different computational paths through the same weights.

Usage:
    python twopass.py "your prompt here"
    python twopass.py --frame epistemic_map "Are SSRIs effective?"
    python twopass.py --delta "Will AI cause mass unemployment?"
    python twopass.py --model lfm2 --endpoint http://localhost:11434/v1 "prompt"
    python twopass.py --json "prompt"
    python twopass.py --quiet "prompt"
    python twopass.py frames
    python twopass.py models
    python twopass.py history [--model MODEL]
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import frames as F
import llm

DIR = Path(__file__).parent
CONFIG_PATH = DIR / "config.json"
RUNS_DIR = DIR / "runs"


# ── config ──────────────────────────────────────────────────────────

def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return {}


def get_opt(args, flag, default=None):
    """Extract --flag value from args list, return (value, remaining_args)."""
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            val = args[idx + 1]
            rest = args[:idx] + args[idx + 2:]
            return val, rest
    return default, args


def has_flag(args, flag):
    """Check and remove a boolean flag."""
    if flag in args:
        args = [a for a in args if a != flag]
        return True, args
    return False, args


# ── pass orchestration ──────────────────────────────────────────────

def run_passes(prompt, endpoint, model, frame_name, temperature, max_tokens):
    """Execute 3-pass pipeline. Returns dict with all outputs."""
    frame = F.get_frame(frame_name)
    if not frame:
        print(f"Unknown frame: {frame_name}")
        print(f"Available: {', '.join(n for n, _ in F.list_frames())}")
        sys.exit(1)

    result = {
        "prompt": prompt,
        "model": model,
        "endpoint": endpoint,
        "frame": frame_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # Pass 1: Raw probe
    print("\n▸ Pass 1 (raw)...", flush=True)
    messages_1 = [{"role": "user", "content": prompt}]
    pass1 = llm.chat(endpoint, model, messages_1, temperature, max_tokens)
    result["pass1"] = pass1

    # Pass 2: Analytical frame
    print("▸ Pass 2 (meta-analysis)...", flush=True)
    filled = F.format_frame(frame, prompt=prompt, pass1=pass1)
    messages_2 = [
        {"role": "system", "content": filled["system"]},
        {"role": "user", "content": filled["user"]},
    ]
    pass2 = llm.chat(endpoint, model, messages_2, temperature, max_tokens)
    result["pass2"] = pass2

    # Pass 3: Synthesis
    print("▸ Pass 3 (synthesis)...", flush=True)
    synth = F.format_synthesis(prompt=prompt, pass1=pass1, pass2=pass2)
    messages_3 = [
        {"role": "system", "content": synth["system"]},
        {"role": "user", "content": synth["user"]},
    ]
    pass3 = llm.chat(endpoint, model, messages_3, temperature, max_tokens)
    result["pass3"] = pass3

    return result


# ── output formatting ───────────────────────────────────────────────

def print_verbose(result):
    """Show all three passes with headers."""
    print("\n" + "=" * 60)
    print("  PASS 1 — Raw Response")
    print("=" * 60)
    print(result["pass1"])

    print("\n" + "=" * 60)
    print(f"  PASS 2 — {result['frame']} analysis")
    print("=" * 60)
    print(result["pass2"])

    print("\n" + "=" * 60)
    print("  PASS 3 — Synthesis")
    print("=" * 60)
    print(result["pass3"])
    print()


def print_quiet(result):
    """Show only the synthesis."""
    print(result["pass3"])


def print_delta(result):
    """Show pass 2 analysis only (the divergence signal)."""
    print("\n" + "=" * 60)
    print("  ATTRACTOR DELTA — where pass 1 and pass 2 diverge")
    print("=" * 60)
    print(result["pass2"])
    print()


def print_json(result):
    """Machine-readable output."""
    print(json.dumps(result, indent=2))


# ── run logging ─────────────────────────────────────────────────────

def save_run(result):
    """Save run to runs/ directory."""
    RUNS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = result["prompt"][:40].replace(" ", "_").replace("/", "-")
    path = RUNS_DIR / f"{ts}_{slug}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Run saved: {path.name}")


def cmd_history(model_filter=None):
    """List past runs."""
    if not RUNS_DIR.exists():
        print("No runs yet.")
        return

    files = sorted(RUNS_DIR.glob("*.json"), reverse=True)
    if not files:
        print("No runs yet.")
        return

    for path in files[:20]:
        with open(path) as f:
            run = json.load(f)
        if model_filter and run.get("model") != model_filter:
            continue
        ts = run.get("timestamp", "?")[:19]
        model = run.get("model", "?")
        frame = run.get("frame", "?")
        prompt = run.get("prompt", "")[:50]
        print(f"  {ts}  [{model}]  ({frame})  {prompt}")


# ── subcommands ─────────────────────────────────────────────────────

def cmd_frames():
    """List available analytical frames."""
    print("\nAvailable frames:\n")
    for name, desc in F.list_frames():
        print(f"  {name:20s} {desc}")
    print()


def cmd_models(endpoint):
    """List models available at endpoint."""
    models = llm.discover_models(endpoint)
    if models:
        print(f"\nModels at {endpoint}:\n")
        for m in models:
            print(f"  {m}")
        print()
    else:
        print(f"No models found at {endpoint}")


# ── main ────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return

    cfg = load_config()

    # Subcommands
    if args[0] == "frames":
        cmd_frames()
        return
    if args[0] == "history":
        model_filter, _ = get_opt(args[1:], "--model")
        cmd_history(model_filter)
        return
    if args[0] == "models":
        endpoint = cfg.get("default_endpoint", "http://localhost:1234/v1")
        endpoint, _ = get_opt(args[1:], "--endpoint", endpoint)
        cmd_models(endpoint)
        return

    # Parse flags for run command
    endpoint, args = get_opt(args, "--endpoint",
                             cfg.get("default_endpoint", "http://localhost:1234/v1"))
    model, args = get_opt(args, "--model", cfg.get("default_model"))
    frame_name, args = get_opt(args, "--frame",
                               cfg.get("default_frame", "bias_regression"))
    temperature = cfg.get("temperature", 0.1)
    max_tokens = cfg.get("max_tokens", 4096)

    quiet, args = has_flag(args, "--quiet")
    delta, args = has_flag(args, "--delta")
    as_json, args = has_flag(args, "--json")
    no_log, args = has_flag(args, "--no-log")

    # Remaining args are the prompt
    prompt = " ".join(args).strip()
    if not prompt:
        print("No prompt provided. Run with --help for usage.")
        sys.exit(1)

    print(f"Endpoint: {endpoint}")
    print(f"Model:    {model or '(default)'}")
    print(f"Frame:    {frame_name}")

    try:
        result = run_passes(prompt, endpoint, model, frame_name,
                            temperature, max_tokens)
    except ConnectionError as e:
        print(f"\nError: {e}")
        print("Is your LLM server running?")
        sys.exit(1)
    except ValueError as e:
        print(f"\nError: {e}")
        sys.exit(1)

    # Output
    if as_json:
        print_json(result)
    elif quiet:
        print_quiet(result)
    elif delta:
        print_delta(result)
    else:
        print_verbose(result)

    # Log
    if cfg.get("log_runs", True) and not no_log:
        save_run(result)


if __name__ == "__main__":
    main()
