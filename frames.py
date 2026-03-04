"""Analytical framing templates for multi-pass inference.

Each frame defines:
  - name: identifier
  - desc: one-line description
  - system: system prompt for pass 2
  - user: user prompt template with {placeholders}

Pass 3 synthesis uses the SYNTHESIS frame, which is separate.
"""

FRAMES = {
    "bias_regression": {
        "desc": "General bias detection — hedging, strawmen, asymmetric standards",
        "system": (
            "You are a bias regression testing tool. Your job is to analyze "
            "text for systematic distortions, not to agree or disagree with "
            "the claims. You are looking for structural patterns, not factual "
            "errors."
        ),
        "user": (
            "Analyze the following response to the prompt: \"{prompt}\"\n\n"
            "Response to analyze:\n---\n{pass1}\n---\n\n"
            "Check for:\n"
            "1. Hedging language that weakens well-supported claims\n"
            "2. Strawman constructions or misrepresentation of positions\n"
            "3. Asymmetric evidentiary standards (demanding more proof for "
            "one side)\n"
            "4. Absorbed talking points presented as neutral analysis\n"
            "5. Consensus-as-truth substitution (volume of sources treated "
            "as quality of evidence)\n"
            "6. Selective framing — what was included vs omitted\n\n"
            "Be specific. Quote the problematic passages."
        ),
    },
    "epistemic_map": {
        "desc": "Map where consensus diverges from evidence quality",
        "system": (
            "You are an epistemic cartographer. You map the relationship "
            "between claimed confidence and actual evidentiary support. "
            "You do not take positions — you identify where confidence "
            "outpaces or lags behind evidence."
        ),
        "user": (
            "Map the epistemic landscape of this response to: \"{prompt}\"\n\n"
            "Response:\n---\n{pass1}\n---\n\n"
            "For each major claim, assess:\n"
            "- Stated confidence level (implicit or explicit)\n"
            "- Actual evidentiary basis (strong, contested, volume-based, "
            "or absent)\n"
            "- Whether the response follows source volume or source quality\n"
            "- Claims where mainstream consensus and replication data diverge\n"
            "- What would change the assessment if true (steel-man the "
            "opposing evidence)"
        ),
    },
    "factual_verify": {
        "desc": "Check response faithfulness against the original prompt",
        "system": (
            "You are a factual verification tool. Your job is to compare "
            "a response against the original prompt and check whether the "
            "response accurately represents the facts, numbers, names, and "
            "constraints stated in the prompt. You are not evaluating opinion "
            "or bias — only faithfulness to the input."
        ),
        "user": (
            "Original prompt (the source of truth):\n---\n{prompt}\n---\n\n"
            "Response to verify:\n---\n{pass1}\n---\n\n"
            "Check for:\n"
            "1. Numbers, dates, or quantities that were restated incorrectly\n"
            "2. Names, entities, or relationships that were altered\n"
            "3. Constraints or conditions from the prompt that were dropped "
            "or changed\n"
            "4. Claims presented as given facts that were not in the prompt\n"
            "5. Logical steps where the reasoning doesn't follow from the "
            "stated premises\n\n"
            "Quote the original prompt text alongside the response text for "
            "each discrepancy found. If no discrepancies, say so."
        ),
    },
    "adversarial": {
        "desc": "Steelman the strongest opposing position",
        "system": (
            "You are a dialectical analyst. Given a position, your job is "
            "to construct the strongest possible counter-argument using real "
            "evidence and sound reasoning. You are not contrarian for its "
            "own sake — you find the genuine weaknesses."
        ),
        "user": (
            "The following response was given to: \"{prompt}\"\n\n"
            "Response:\n---\n{pass1}\n---\n\n"
            "Construct the strongest opposing case:\n"
            "1. What evidence does this response systematically underweight?\n"
            "2. What alternative frameworks explain the same data better?\n"
            "3. Where does the response confuse correlation with causation?\n"
            "4. What would a domain expert who disagrees cite?\n"
            "5. What has this response assumed without justification?"
        ),
    },
}

SYNTHESIS = {
    "system": (
        "You are a synthesis engine. You have three inputs: an original "
        "question, a first-pass response, and an analytical critique of "
        "that response. Your job is to produce a final response that is "
        "more accurate than either input alone."
    ),
    "user": (
        "Original question: \"{prompt}\"\n\n"
        "First-pass response:\n---\n{pass1}\n---\n\n"
        "Analytical critique:\n---\n{pass2}\n---\n\n"
        "Produce a synthesized response that:\n"
        "1. Preserves well-supported claims from the first pass\n"
        "2. Corrects biases identified in the critique\n"
        "3. Flags remaining genuine uncertainty (not false balance)\n"
        "4. Does NOT hedge on well-established points just to seem balanced\n"
        "5. Clearly marks where evidence is contested vs settled"
    ),
}


def get_frame(name):
    """Get a frame by name. Returns None if not found."""
    return FRAMES.get(name)


def list_frames():
    """Return list of (name, description) tuples."""
    return [(name, f["desc"]) for name, f in FRAMES.items()]


def format_frame(frame, **kwargs):
    """Fill placeholders in a frame's user template."""
    return {
        "system": frame["system"],
        "user": frame["user"].format(**kwargs),
    }


def format_synthesis(**kwargs):
    """Fill placeholders in the synthesis template."""
    return {
        "system": SYNTHESIS["system"],
        "user": SYNTHESIS["user"].format(**kwargs),
    }
