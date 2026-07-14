from agents.random_agent import RandomAgent


def test_random_agent_returns_valid_action():
    agent = RandomAgent(seed=1)

    result = agent.act("You are in a room.", ["look", "move north", "take key"])

    assert result.raw_output in ["look", "move north", "take key"]
    assert result.parsed_action == result.raw_output
    assert result.was_legal is True


def test_random_agent_is_reproducible_with_seed():
    actions = ["look", "move north", "take key"]
    agent_a = RandomAgent(seed=123)
    agent_b = RandomAgent(seed=123)

    outputs_a = [agent_a.act("obs", actions).parsed_action for _ in range(10)]
    outputs_b = [agent_b.act("obs", actions).parsed_action for _ in range(10)]

    assert outputs_a == outputs_b


def test_random_agent_can_reset_to_an_episode_seed():
    actions = ["look", "move north", "take key"]
    agent = RandomAgent()

    agent.reset(seed=456)
    first = [agent.act("obs", actions).parsed_action for _ in range(5)]
    agent.reset(seed=456)
    repeated = [agent.act("obs", actions).parsed_action for _ in range(5)]

    assert first == repeated
