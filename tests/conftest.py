import os

import pytest

os.environ["LOANPILOT_TRACES"] = "0"

from loanpilot.llm.base import LLMResponse, ToolCall, Usage  # noqa: E402
from loanpilot.schemas import Application  # noqa: E402


class ScriptedClient:
    """Fake LLM that replays a fixed list of responses (a str = final text, a list = tool calls)."""

    name, model = "scripted", "scripted-1"

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        self.seen.append(messages)
        step = self.script.pop(0) if self.script else "{}"
        if isinstance(step, list):
            calls = [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(step)]
            return LLMResponse("", calls, Usage(10, 5), self.model, "tool_use")
        return LLMResponse(step, [], Usage(10, 5), self.model, "end_turn")


@pytest.fixture
def good_app() -> Application:
    return Application(
        applicant_name="Test Applicant", age=32, employment_type="salaried", monthly_income=120_000,
        existing_emi=5_000, current_job_years=4, total_experience_years=9, bureau_score=780,
        enquiries_3m=1, property_value=8_000_000, loan_amount=5_000_000, tenure_years=20, annual_rate_pct=8.6,
    )
