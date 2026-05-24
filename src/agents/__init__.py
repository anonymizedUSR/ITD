"""Agent factories.

``DemoAgent`` is vendored verbatim from reasoning-bank (see NOTICE).
``InjectedAgent`` is a thin subclass that prepends a synthesized Experience
(from the ITD) to the system message — the only addition needed to drive the
On-demand / Failure-triggered reuse modes.
"""
from __future__ import annotations

from .react_agent import DemoAgent, DemoAgentArgs


class InjectedAgent(DemoAgent):
    """DemoAgent that prepends an Experience.description to the system message."""

    def __init__(self, model_name: str, injected_context: str = ""):
        super().__init__(model_name)
        self.injected_context = injected_context or ""

    def get_action(self, obs):
        if not self.injected_context:
            return super().get_action(obs)

        system_msg = (
            "# Past Experiences (from prior tasks on this site)\n"
            f"{self.injected_context.strip()}\n\n"
            "# Instructions\n"
            "Review the current state of the page and all other information to find the best\n"
            "possible next action to accomplish your goal. Your answer will be interpreted\n"
            "and executed by a program, make sure to follow the formatting instructions.\n\n"
            f"# Goal:\n{obs['goal']}"
        )
        prompt = (
            f"# Current Accessibility Tree:\n{obs['axtree_txt']}\n\n"
            f"# Action Space\n"
            f"{self.action_set.describe(with_long_description=False, with_examples=True)}\n\n"
            "Here is an example with chain of thought of a valid action when clicking on a button:\n"
            "\"\n"
            "In order to accomplish my goal I need to click on the button with bid 12\n"
            "```click(\"12\")```\n"
            "\"\n"
        )
        resp = self.openai_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content, {}


__all__ = ["DemoAgent", "DemoAgentArgs", "InjectedAgent"]
