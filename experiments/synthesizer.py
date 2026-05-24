"""Experience synthesis.

Three reuse strategies are supported, plus the Combined baseline:

    examples     - raw retrieved traces injected as few-shot demonstrations.
    rules        - LLM-distilled DO / DON'T directives.
    reflections  - LLM-distilled strategic summary.
    all          - reflection + rules + examples in one prompt (Combined).

The Rules and Reflections prompts are reproduced verbatim from the prompts
used to produce the reported numbers. The Combined ordering matches the spec:
the reflection comes first, the rule list second, and the raw examples last.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.clients.openrouter_client import OpenRouterClient


# ---------------------------------------------------------------------------
# Synthesizer prompts
# ---------------------------------------------------------------------------

DEFAULT_WEB_CONTEXT = (
    "You navigate WebArena websites using browser actions: click, fill, "
    "scroll, hover, keyboard_press, goto, go_back, select_option, "
    "send_msg_to_user. Actions reference DOM elements by numeric IDs like "
    'click("153"), but those IDs change between page loads and across '
    "different pages - rules must describe element roles (e.g. 'the Issues "
    "sidebar link') and URL patterns, never specific IDs."
)


RULE_SYNTHESIS_PROMPT = """\
**ROLE**
You are a highly skilled expert in web navigation and behavioral pattern \
extraction. You excel at distilling complex agent trajectories into precise, \
reusable action rules. Your task is to extract conditional action patterns \
and to state what to do and what not to do in specific situations.

**CONTEXT**
{context}

**TRAJECTORIES**
Each trajectory is labeled **SUCCESS** or **FAIL**. Trajectories with similar \
task types share common UI workflows.

{experiences}

**INSTRUCTIONS**
Before writing rules, identify the recurring action patterns inside a \
`<think>` block:
1. For each successful trajectory, extract the working action sequence: which \
pages, which elements, which fields, in what order.
2. For each failed trajectory, extract the failing action sequence and \
compare failing action sequences with successful ones to identify differences \
in action patterns.
3. Generalize these into conditional rules of the form: "when [situation], \
do [action sequence]" or "when [situation], never do [action]". Name concrete \
UI elements (button labels, menu items, field names, URL paths) but replace \
variable content with placeholders like `{{repo_name}}`, `{{username}}`, \
`{{search_query}}`.

If all trajectories are successes, extract the shared workflow. If all are \
failures, identify failing action sequences and contrast them with successful \
ones.

**OUTPUT FORMAT**
After `</think>`, output rules in exactly this format:

```
DO RULES:
- DO: [rule]
- DO: [rule]
...

DON'T RULES:
- DON'T: [rule]
- DON'T: [rule]
...
```

**WHAT MAKES A GOOD RULE**
- Names the task type: "when reviewing products", "when creating a repository".
- References concrete UI elements: button labels, menu items, form fields, \
page sections, URL patterns.
- Describes the action sequence: go to X, click Y, fill Z.
- Uses placeholders for variable content (`{{product_name}}`) but keeps fixed \
UI labels as-is.

**WHAT MAKES A BAD RULE**
- Vague: "navigate carefully", "use the right tool".
- Abstract: "verify your actions", "be efficient".
- No mention of any specific UI element or action sequence.

**CONSTRAINTS**
- 3-5 DO rules and 3-5 DON'T rules.
- No DOM IDs: describe elements by their visible label or role.
- No session numbers.
- Each rule: 1-3 sentences, specific enough to follow step by step.
- Do NOT explain why actions succeed or fail. Only extract and generalize \
action patterns."""


REFLECTION_SYNTHESIS_PROMPT = """\
**ROLE**
You are a highly skilled expert in web navigation and behavioral analysis. \
You excel at identifying the causal factors behind agent success and failure, \
and at synthesizing these into actionable insights. Your task is to analyze \
why trajectories succeeded or failed and to explain the underlying reasons.

**CONTEXT**
{context}

**TRAJECTORIES**
{experiences}

**INSTRUCTIONS**
Before writing your reflection, analyze the causal factors step by step \
inside a `<think>` block:
1. For each successful trajectory, explain *why* it worked: what was the key \
decision or reasoning that led to the right action sequence?
2. For each failed trajectory, explain *why* it failed: what caused the agent \
to choose the wrong action, and what reasoning would have led to the correct \
one?
3. Contrast success vs. failure: what difference in reasoning or \
decision-making explains the different outcomes?

**OUTPUT FORMAT**
After `</think>`, write a single paragraph (3-5 sentences) starting with \
`"Based on previous trajectories:"`.

The paragraph should be grounded in concrete actions and UI elements:
- Which pages, buttons, and fields were involved.
- What worked or what went wrong and why.
- What the agent should do (or avoid) next time on a similar task.

Use placeholders for variable content (`{{product_name}}`, `{{search_query}}`) \
but keep fixed UI labels as-is.

**GOOD REFLECTION EXAMPLE**
"Based on previous trajectories: when looking for reviewers who mention a \
specific topic, the agent correctly navigated to the product's review section \
by clicking the 'Reviews' tab, then scrolled through all review pages before \
answering. The key was reading all reviews rather than stopping at the first \
match. For similar review-search tasks, always paginate through the full \
review list using the 'Next' button at the bottom before compiling the final \
answer."

**BAD REFLECTION EXAMPLE**
"Based on previous trajectories: the agent should be more careful and thorough. \
It should verify its actions and not rush to conclusions. Better planning \
would help."

**CONSTRAINTS**
- No DOM IDs: describe elements by their visible label or role.
- No session numbers.
- Every sentence should reference a concrete action or UI element.
- Replace variable content with placeholders but keep fixed UI labels concrete."""


# ---------------------------------------------------------------------------
# Trace -> text helpers
# ---------------------------------------------------------------------------

def _outcome(t: Dict) -> str:
    return "SUCCESS" if t.get("label") == "success" else "FAIL"


def _format_one_trajectory(t: Dict, max_steps: int = 12) -> str:
    lines = [
        f"{_outcome(t)} - horizon={t['horizon']}  category={t['quality_category']}",
        f"Task: {t.get('task_desc', '')}",
    ]
    for s in t.get("steps", [])[:max_steps]:
        lines.append(f"Step {s['step_index']}: Action: {s['action']}")
    return "\n".join(lines)


def _format_trajectories_grouped(traces: List[Dict]) -> str:
    successes, failures = [], []
    for t in traces:
        (successes if t.get("label") == "success" else failures).append(t)
    blocks: List[str] = []
    if successes:
        blocks.append("Successful trajectories:\n")
        for t in successes:
            blocks.append(_format_one_trajectory(t))
            blocks.append("")
    if failures:
        blocks.append("Failed trajectories:\n")
        for t in failures:
            blocks.append(_format_one_trajectory(t))
            blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def _format_examples_block(traces: List[Dict]) -> str:
    """Rich examples block used for the `examples` and `all` strategies."""
    header = (
        "PAST EXPERIENCES from prior tasks on this website:\n"
        "Treat these as demonstrations: follow the same approach as the "
        "successful ones, and avoid the approach taken in the failed ones.\n"
    )
    return header + "\n" + _format_trajectories_grouped(traces)


# ---------------------------------------------------------------------------
# LLM distillation
# ---------------------------------------------------------------------------

def _llm_distill(traces: List[Dict], prompt_template: str,
                 synthesizer_model: str,
                 context: str = DEFAULT_WEB_CONTEXT) -> str:
    body = prompt_template.format(
        context=context,
        experiences=_format_trajectories_grouped(traces),
    )
    client = OpenRouterClient(model=synthesizer_model)
    return client.chat([{"role": "user", "content": body}])


def _wrap_rules(raw: str) -> str:
    return (
        "BEHAVIORAL RULES FROM PAST EXPERIENCES\n"
        "Follow these rules when performing actions.\n\n"
        + raw.strip()
        + "\n\nApply these rules to your current decision."
    )


def _wrap_reflection(raw: str) -> str:
    return (
        "REFLECTION FROM PAST EXPERIENCES\n\n"
        + raw.strip()
        + "\n\nUse this reflection to guide your behavior."
    )


def synthesize_experience(traces: List[Dict], strategy: str,
                          synthesizer_model: Optional[str] = None,
                          context: str = DEFAULT_WEB_CONTEXT,
                          ) -> Tuple[str, Dict]:
    """Synthesize an Experience.description from retrieved traces.

    Returns ``(description, metadata)``; ``metadata`` is the row payload for
    :py:meth:`ITDDatabase.insert_experience`.
    """
    trace_ids = [t["trace_id"] for t in traces]

    if strategy == "examples":
        return _format_examples_block(traces), {
            "strategy": "examples",
            "synthesizer": None,
            "prompt": None,
            "trace_ids": trace_ids,
        }

    if strategy == "rules":
        if synthesizer_model is None:
            raise ValueError("rules strategy requires a synthesizer model")
        desc = _wrap_rules(_llm_distill(traces, RULE_SYNTHESIS_PROMPT,
                                        synthesizer_model, context))
        return desc, {
            "strategy": "rules",
            "synthesizer": synthesizer_model,
            "prompt": RULE_SYNTHESIS_PROMPT,
            "trace_ids": trace_ids,
        }

    if strategy == "reflections":
        if synthesizer_model is None:
            raise ValueError("reflections strategy requires a synthesizer model")
        desc = _wrap_reflection(_llm_distill(traces, REFLECTION_SYNTHESIS_PROMPT,
                                             synthesizer_model, context))
        return desc, {
            "strategy": "reflections",
            "synthesizer": synthesizer_model,
            "prompt": REFLECTION_SYNTHESIS_PROMPT,
            "trace_ids": trace_ids,
        }

    if strategy == "all":
        if synthesizer_model is None:
            raise ValueError("'all' strategy requires a synthesizer model")
        reflection = _wrap_reflection(_llm_distill(
            traces, REFLECTION_SYNTHESIS_PROMPT, synthesizer_model, context))
        rules = _wrap_rules(_llm_distill(
            traces, RULE_SYNTHESIS_PROMPT, synthesizer_model, context))
        examples = _format_examples_block(traces)
        body = "\n\n".join([reflection, rules, examples])
        return body, {
            "strategy": "examples",
            "synthesizer": synthesizer_model,
            "prompt": "reflection + rules + examples",
            "trace_ids": trace_ids,
        }

    raise ValueError(f"unknown reuse strategy: {strategy}")
