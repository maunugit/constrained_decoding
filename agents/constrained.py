"""Choice-constrained agents with explicitly controlled constraint tightness."""


from typing import Literal

import outlines
from llama_cpp import Llama
from outlines.types import Choice

from agents.base import Agent, AgentResult
from agents.prompting import build_prompt
from agents.unconstrained import HISTORY_WINDOW
from config import LOCAL_GENERATION_SETTINGS


ChoiceScope = Literal["canonical", "state_valid"]


class ChoiceAgent(Agent):
    """Constrain generation to either canonical or currently valid actions.

    ``canonical`` constrains output to the puzzle-wide action space. It
    guarantees exact parseability while leaving state legality to the model.
    ``state_valid`` constrains output to the actions valid in the current state,
    guaranteeing both exact parseability and legality.

    Both conditions use the same prompt, model, Outlines ``Choice`` mechanism,
    and sampling settings. Only the set supplied to the constraint changes.
    """

    # Class-level default so instances built without __init__ keep Experiment 1 behaviour.
    prompt_variant = "exp1"

    def __init__(self, llm: Llama, scope: ChoiceScope, prompt_variant: str = "exp1"):
        if scope not in ("canonical", "state_valid"):
            raise ValueError(f"Unknown Choice constraint scope: {scope!r}")
        self.llm = llm
        self.model = outlines.from_llamacpp(llm)
        self.scope = scope
        self.prompt_variant = prompt_variant
        self.recent_actions: list[str] = []

    def act(
        self,
        observation: str,
        valid_actions: list[str],
        action_space: list[str] | None = None,
    ) -> AgentResult:
        prompt = build_prompt(
            self.prompt_variant,
            observation,
            valid_actions,
            action_space,
            self.recent_actions[-HISTORY_WINDOW:],
        )
 
        if self.scope == "canonical":
            if action_space is None:
                raise ValueError(
                    "Canonical Choice requires the puzzle-wide action_space"
                )
            constraint_actions = action_space
        else:
            constraint_actions = valid_actions

        generator = outlines.Generator(self.model, Choice(constraint_actions))
        raw_output = generator(prompt, **LOCAL_GENERATION_SETTINGS)
        was_legal = raw_output in valid_actions
        if was_legal:
            # Match the unconstrained condition's history semantics: the prompt
            # records actions applied to the environment, not failed attempts.
            self.recent_actions.append(raw_output)

        return AgentResult(
            raw_output=raw_output,
            parsed_action=raw_output,
            was_legal=was_legal,
            parse_method="exact",
            was_exact=True,
        )

    def reset(self, seed: int | None = None) -> None:
        self.recent_actions = []
        if seed is not None:
            self.llm.set_seed(seed)
