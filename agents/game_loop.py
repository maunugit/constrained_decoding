"""Game loop that runs an agent through a puzzle episode."""

from dataclasses import dataclass, field

from agents.base import Agent, AgentResult
from environment.puzzle_base import Puzzle


@dataclass
class StepRecord:
    """Record of a single step in an episode."""
    step_number: int
    observation: str
    valid_actions: list[str]
    agent_result: AgentResult
    action_taken: str | None  # action actually applied (None if parse failed)
    reward: float
    done: bool

    def to_dict(self) -> dict:
        return {
            "step_number": self.step_number,
            "observation": self.observation,
            "valid_actions": self.valid_actions,
            "raw_output": self.agent_result.raw_output,
            "parsed_action": self.agent_result.parsed_action,
            "was_legal": self.agent_result.was_legal,
            "action_taken": self.action_taken,
            "reward": self.reward,
            "done": self.done,
        }


@dataclass
class EpisodeResult:
    """Result of a complete episode."""
    steps: list[StepRecord] = field(default_factory=list)
    success: bool = False
    total_reward: float = 0.0
    parse_failures: int = 0
    illegal_actions: int = 0
    puzzle_name: str = ""

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "total_steps": len(self.steps),
            "total_reward": self.total_reward,
            "parse_failures": self.parse_failures,
            "illegal_actions": self.illegal_actions,
            "puzzle_name": self.puzzle_name,
            "steps": [s.to_dict() for s in self.steps],
        }


def run_episode(agent: Agent, puzzle: Puzzle, max_steps: int = 50) -> EpisodeResult:
    """Run one episode: agent plays the puzzle until done or max_steps reached."""
    agent.reset()
    state = puzzle.create_initial_state()
    result = EpisodeResult(puzzle_name=puzzle.name)

    for step_num in range(1, max_steps + 1):
        observation = puzzle.get_observation(state)
        valid_actions = puzzle.get_valid_actions(state)

        agent_result = agent.act(observation, valid_actions)

        action_taken = None
        reward = 0.0
        done = False

        if agent_result.parsed_action is None:
            # Parse failure — agent produced gibberish
            result.parse_failures += 1
        elif agent_result.parsed_action not in valid_actions:
            # Parsed an action but it's not currently valid
            result.illegal_actions += 1
        else:
            # Valid action — apply it
            action_taken = agent_result.parsed_action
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
        ))

        if done:
            result.success = True
            break

    return result
