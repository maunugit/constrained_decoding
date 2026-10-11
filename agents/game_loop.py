"""Game loop that runs an agent through a puzzle episode."""

from dataclasses import dataclass, field

from agents.base import Agent, AgentResult
from environment.puzzle_base import Puzzle

# Experiment 2 environment feedback, shown after a failed attempt only.
FEEDBACK_VERSION = "env_feedback_v1"
FEEDBACK_PARSE_FAILURE = "Your last response was not a recognised action."
FEEDBACK_ILLEGAL = 'Your last action "{action}" is not possible right now.'


@dataclass
class StepRecord:
    """Record of a single step in an episode."""
    step_number: int
    observation: str
    valid_actions: list[str]
    agent_result: AgentResult
    action_taken: str | None  # action actually applied (None if invalid)
    reward: float
    done: bool
    was_exact_action: bool = False
    was_parseable: bool = False
    was_legal: bool = False
    # Experiment 2 only: None = feedback disabled; "" = enabled but none shown.
    environment_feedback: str | None = None

    def to_dict(self) -> dict:
        record = {
            "step_number": self.step_number,
            "observation": self.observation,
            "valid_actions": self.valid_actions,
            "raw_output": self.agent_result.raw_output,
            "parsed_action": self.agent_result.parsed_action,
            "parse_method": self.agent_result.parse_method,
            "was_exact_action": self.was_exact_action,
            "was_parseable": self.was_parseable,
            "was_legal": self.was_legal,
            "action_taken": self.action_taken,
            "reward": self.reward,
            "done": self.done,
        }
        if self.environment_feedback is not None:
            record["environment_feedback"] = self.environment_feedback
        return record


@dataclass
class EpisodeResult:
    """Result of a complete episode."""
    steps: list[StepRecord] = field(default_factory=list)
    success: bool = False
    total_reward: float = 0.0
    exact_action_outputs: int = 0
    parseable_actions: int = 0
    parser_recoveries: int = 0
    legal_actions: int = 0
    parse_failures: int = 0
    illegal_actions: int = 0
    puzzle_name: str = ""
    episode_seed: int | None = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "total_steps": len(self.steps),
            "total_reward": self.total_reward,
            "exact_action_outputs": self.exact_action_outputs,
            "parseable_actions": self.parseable_actions,
            "parser_recoveries": self.parser_recoveries,
            "legal_actions": self.legal_actions,
            "parse_failures": self.parse_failures,
            "illegal_actions": self.illegal_actions,
            "puzzle_name": self.puzzle_name,
            "episode_seed": self.episode_seed,
            "steps": [s.to_dict() for s in self.steps],
        }


def run_episode(
    agent: Agent,
    puzzle: Puzzle,
    max_steps: int = 50,
    seed: int | None = None,
    env_feedback: bool = False,
) -> EpisodeResult:
    """Run one episode: agent plays the puzzle until done or max_steps reached.

    With ``env_feedback`` (Experiment 2), a one-line environment message about
    the previous attempt is appended to the observation the agent receives
    after a parse failure or an illegal action. The logged ``observation``
    stays the raw environment text; the message is logged separately.
    """
    agent.reset(seed=seed)
    state = puzzle.create_initial_state()
    action_space = puzzle.get_action_space()
    result = EpisodeResult(puzzle_name=puzzle.name, episode_seed=seed)

    feedback = ""
    for step_num in range(1, max_steps + 1):
        observation = puzzle.get_observation(state)
        valid_actions = puzzle.get_valid_actions(state)
        shown_observation = f"{observation}\n{feedback}" if feedback else observation

        agent_result = agent.act(shown_observation, valid_actions, action_space)

        parsed_action = agent_result.parsed_action
        was_parseable = parsed_action is not None
        was_legal = parsed_action in valid_actions if parsed_action is not None else False
        stripped_output = agent_result.raw_output.strip()
        was_exact_action = (
            stripped_output in action_space and parsed_action == stripped_output
        )

        # Store the game loop's authoritative classification on the agent
        # result too, so direct consumers cannot observe contradictory flags.
        agent_result.was_legal = was_legal
        agent_result.was_exact = was_exact_action

        if was_exact_action:
            result.exact_action_outputs += 1
        if was_parseable:
            result.parseable_actions += 1
            if not was_exact_action:
                result.parser_recoveries += 1

        action_taken = None
        reward = 0.0
        done = False

        if not was_parseable:
            # The output could not be mapped to any puzzle-wide action.
            result.parse_failures += 1
        elif not was_legal:
            # Recognized action, but it is not currently valid.
            result.illegal_actions += 1
        else:
            # Valid action — apply it
            action_taken = parsed_action
            result.legal_actions += 1
            state, reward, done = puzzle.step(state, action_taken)

        result.total_reward += reward
        result.steps.append(StepRecord(
            step_number=step_num,
            observation=observation,
            valid_actions=valid_actions,
            agent_result=agent_result,
            action_taken=action_taken,
            reward=reward,
            done=done,
            was_exact_action=was_exact_action,
            was_parseable=was_parseable,
            was_legal=was_legal,
            environment_feedback=feedback if env_feedback else None,
        ))

        if env_feedback:
            if not was_parseable:
                feedback = FEEDBACK_PARSE_FAILURE
            elif not was_legal:
                feedback = FEEDBACK_ILLEGAL.format(action=parsed_action)
            else:
                feedback = ""

        if done:
            result.success = True
            break

    return result
