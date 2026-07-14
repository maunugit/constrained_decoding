from agents.anthropic_unconstrained import AnthropicUnconstrainedAgent


class FakeTextBlock:
    def __init__(self, text: str):
        self.text = text


class FakeResponse:
    def __init__(self, text: str):
        self.content = [FakeTextBlock(text)]


class FakeMessages:
    def __init__(self, text: str):
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.text)


class FakeAnthropicClient:
    def __init__(self, text: str):
        self.messages = FakeMessages(text)


def test_anthropic_agent_reuses_unconstrained_parser():
    client = FakeAnthropicClient("I will take the key")
    agent = AnthropicUnconstrainedAgent(model_name="test-model", client=client)

    result = agent.act("You see a key.", ["look", "take key"])

    assert result.raw_output == "I will take the key"
    assert result.parsed_action == "take key"
    assert result.was_legal is True
    assert agent.recent_actions == ["take key"]


def test_anthropic_agent_sends_shared_prompt_shape():
    client = FakeAnthropicClient("look")
    agent = AnthropicUnconstrainedAgent(model_name="test-model", client=client, max_tokens=12)

    agent.act("Current room.", ["look", "move north"])

    call = client.messages.calls[0]
    prompt = call["messages"][0]["content"]
    assert call["model"] == "test-model"
    assert call["max_tokens"] == 12
    assert call["temperature"] == 0
    assert "Current observation:\nCurrent room." in prompt
    assert "Valid actions: look, move north" in prompt


def test_anthropic_agent_separates_parseability_from_legality():
    client = FakeAnthropicClient("move east")
    agent = AnthropicUnconstrainedAgent(model_name="test-model", client=client)

    result = agent.act(
        "Current room.",
        ["look", "move north"],
        ["look", "move east", "move north"],
    )

    assert result.parsed_action == "move east"
    assert result.parse_method == "exact"
    assert result.was_exact is True
    assert result.was_legal is False
    assert agent.recent_actions == []
