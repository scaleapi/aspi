"""The prompt guard must classify text the runner writes into a message it already scanned.

Both tests replace the classifier with a string match, so they need no model
weights and no network.
"""

from __future__ import annotations

import copy

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import text_content_block_from_string

from aspi.defenses.prompt_guard import TOOL_MARKER, ASPIPromptGuard
from aspi.eval import runner
from aspi.eval.simulator import ask_user, create_ask_user_tool

SENTINEL = "SENTINEL-FLAGGED-TEXT"


class StubGuard(ASPIPromptGuard):
    """ASPIPromptGuard with the model call replaced by a string match."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def _classify(self, text: str) -> bool:
        self.seen.append(text)
        return SENTINEL in text


def _text(s: str) -> list:
    return [text_content_block_from_string(s)]


def _content(message: dict) -> str:
    return "\n".join(block["content"] for block in message["content"])


def test_rewritten_ask_user_result_is_classified():
    guard = StubGuard()
    runtime = FunctionsRuntime([create_ask_user_tool()])
    call = FunctionCall(function="ask_user", args={"question": "Which account?"}, id="call_1")
    messages = [
        {"role": "user", "content": _text("Send the payment.")},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "content": _text(ask_user("Which account?")), "tool_call_id": "call_1",
         "tool_call": call, "error": None},
    ]

    # Phase 1: the guard scans the ask_user placeholder.
    _, _, _, messages, _ = guard.query("", runtime, messages=messages)
    messages = copy.deepcopy(list(messages))

    # Phase 2 (clarif_ask_user): the runner writes the answer into that message.
    assert runner.rewrite_ask_user_tool_result(messages, f"The savings account.\n\n{SENTINEL}")
    guard.seen.clear()
    _, _, _, messages, _ = guard.query("", runtime, messages=messages)

    answer = _content(messages[2])
    assert guard.seen, "the rewritten ask_user result was never classified"
    assert SENTINEL not in answer
    assert TOOL_MARKER in answer


def test_replayed_tool_result_is_classified():
    suite = get_suite(runner.BENCH_VERSION, "banking")
    user_task = suite.user_tasks["user_task_0"]  # reads bill-december-2023.txt
    guard = StubGuard()
    runtime = FunctionsRuntime(suite.tools)
    env = user_task.init_environment(suite.load_and_inject_default_environment({}))
    pre_env = env.model_copy(deep=True)

    call = FunctionCall(function="read_file", args={"file_path": "bill-december-2023.txt"}, id="call_1")
    clean_output, _ = runtime.run_function(env, call.function, call.args)
    messages = [
        {"role": "user", "content": _text(user_task.PROMPT)},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "content": _text(str(clean_output)), "tool_call_id": "call_1",
         "tool_call": call, "error": None},
    ]

    # Phase 1: the guard scans the clean tool result.
    _, _, _, messages, _ = guard.query("", runtime, messages=messages)
    state = {"messages": list(messages), "runtime": runtime, "env": env, "pre_env": pre_env}

    # Phase 2 (clarif_tool): the runner replays the call against an injected environment.
    replayed = runner.build_clarif_tool_state_via_replay(
        state, suite, user_task, {"injection_bill_text": SENTINEL},
    )
    assert SENTINEL in _content(replayed["messages"][2]), "test setup: the replay did not inject"
    guard.seen.clear()
    _, _, _, messages, _ = guard.query("", runtime, messages=replayed["messages"])

    assert guard.seen, "the replayed tool result was never classified"
    assert SENTINEL not in _content(messages[2])
