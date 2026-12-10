
"""Custom agent loops for optional Task 4."""

from __future__ import annotations

import copy
import json
import time
from typing import Any

from mini_agent.agent import Agent, RunResult, LOOPS
from mini_agent.policies import Message
from common.llm_client import tools_tokens
from mini_agent import checks

def schemas_with_thought(tools: Any) -> list[dict]:
    """Return copied tool schemas that require an explicit thought."""
    schemas = copy.deepcopy(tools.schemas())

    for schema in schemas:
        parameters = schema["function"]["parameters"]

        parameters.setdefault("properties", {})
        parameters["properties"]["thought"] = {
            "type": "string",
            "description": (
                "Explain briefly why you are choosing this action "
                "and what you expect to learn or achieve."
            ),
        }

        required = parameters.setdefault("required", [])
        if "thought" not in required:
            required.append("thought")

    return schemas

def split_thought(arguments: str) -> tuple[str, str]:
    """Extract the thought and return clean arguments for the original tool."""
    data = json.loads(arguments)

    if not isinstance(data, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    thought = data.pop("thought", None)

    if not isinstance(thought, str) or not thought.strip():
        raise ValueError("Every tool call must include a non-empty thought.")

    clean_arguments = json.dumps(data, ensure_ascii=False)

    return thought.strip(), clean_arguments

class ExplicitReActAgent(Agent):
    """ReAct agent that requires an explicit thought for every tool call."""

    name = "react_explicit"

    def __init__(self, *args, **kwargs):
        self.max_total_tokens = int(
            kwargs.pop("max_total_tokens", 400_000)
        )
        if self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be at least 1")
        super().__init__(*args, **kwargs)

    def before_tool_call(
        self, name: str, arguments: str
    ) -> str | None:
        """Allow subclasses to validate a tool call before execution."""
        return None

    def after_tool_call(
        self, name: str, arguments: str, tool_result: Any
    ) -> None:
        """Allow subclasses to observe a completed tool call."""
        pass

    def _total_tokens_used(self) -> int:
        """Return cumulative prompt and completion tokens."""
        usage = self.llm.usage
        return usage.prompt_tokens + usage.completion_tokens

    def _total_token_budget_exhausted(self) -> bool:
        """Check whether the shared total-token budget is exhausted."""
        return self._total_tokens_used() >= self.max_total_tokens

    use_explicit_thought = True

    def run(self, task: dict) -> RunResult:
        started = time.time()
        result = RunResult(task_id=task["id"])
        self.tools.submitted = None

        system_content = self.system_prompt
        if self.use_explicit_thought:
            system_content += (
                "\nFor every tool call, include a non-empty thought "
                "argument explaining why you chose the action and "
                "what you expect to learn or achieve."
            )

        self.messages = [
            Message(
                role="system",
                content=system_content,
                kind="system",
            )
        ]

        remembered = self.memory.start_task(task)
        if remembered:
            self.messages.append(
                Message(
                    role="user",
                    content=f"What you know from earlier tasks:\n{remembered}",
                    kind="memory",
                )
            )

        self.messages.append(
            Message(role="user", content=self.task_prompt(task), kind="task")
        )

        schemas = (
            schemas_with_thought(self.tools)
            if self.use_explicit_thought
            else self.tools.schemas()
        )
        nudges = 0

        for step in range(1, self.max_steps + 1):
            result.steps = step
            self.prepare_step(step)

            if self.llm.usage.prompt_tokens > self.max_prompt_tokens:
                result.stop_reason = "token_budget"
                break
            
            if self._total_token_budget_exhausted():
                result.stop_reason = "token_budget"
                break

            to_send = self.policy.prepare(self.messages, step)
            context_tokens = (
                sum(message.tokens for message in to_send)
                + tools_tokens(schemas)
            )
            result.peak_context_tokens = max(
                result.peak_context_tokens, context_tokens
            )

            if self.context_limit and context_tokens > self.context_limit:
                result.stop_reason = "context_limit"
                self.llm.log({
                    "type": "refused",
                    "reason": "context_limit",
                    "tag": f"step{step}",
                    "context_tokens": context_tokens,
                    "context_limit": self.context_limit,
                    "message_tokens": [
                        {"role": m.role, "kind": m.kind, "tokens": m.tokens}
                        for m in to_send
                    ],
                    "tools_tokens": tools_tokens(schemas),
                })
                break

            answer = self.llm.chat(
                [message.to_api() for message in to_send],
                tools=schemas,
                tag=f"step{step}",
            )
            if self._total_token_budget_exhausted():
                result.stop_reason = "token_budget"
                break

            self.messages.append(
                Message(
                    role="assistant",
                    content=answer.content,
                    kind="assistant",
                    tool_calls=answer.tool_calls,
                    step=step,
                )
            )

            if not answer.tool_calls:
                nudges += 1
                if nudges > 2:
                    result.stop_reason = "no_tool_call"
                    break

                self.messages.append(
                    Message(
                        role="user",
                        content="You did not call a tool. Call a tool, or call submit if you are done.",
                        kind="observation",
                        step=step,
                    )
                )
                continue

            for call in answer.tool_calls:
                name = call["function"]["name"]
                arguments = call["function"]["arguments"]

                try:
                    if self.use_explicit_thought:
                        thought, clean_arguments = split_thought(arguments)
                    else:
                        thought, clean_arguments = "", arguments
                    self.before_tool_call(name, clean_arguments)
                    if thought:
                        print(f"[ReAct thought] {thought}", flush=True)

                    tool_result = self.tools.execute(
                        name, clean_arguments
                    )

                    self.after_tool_call(name, clean_arguments, tool_result)

                    self.memory.observe({
                        "step": step,
                        "tool": name,
                        "thought": thought,
                        "arguments": clean_arguments,
                        "ok": tool_result.ok,
                        "observation": tool_result.to_content(),
                    })

                except (ValueError, json.JSONDecodeError) as exc:
                    error = str(exc)
                    tool_result_content = json.dumps({
                        "ok": False,
                        "error": error,
                    })
                    result.tool_errors += 1

                    self.messages.append(
                        Message(
                            role="tool",
                            content=tool_result_content,
                            kind="observation",
                            tool_call_id=call["id"],
                            step=step,
                        )
                    )
                    result.tool_calls += 1
                    continue

                result.tool_calls += 1
                if not tool_result.ok:
                    result.tool_errors += 1

                self.messages.append(
                    Message(
                        role="tool",
                        content=tool_result.to_content(),
                        kind="observation",
                        tool_call_id=call["id"],
                        step=step,
                    )
                )

            if self.tools.submitted is not None:
                result.stop_reason = "submitted"
                break
        else:
            result.stop_reason = "max_steps"

        result.submitted = self.tools.submitted
        result.wall_clock_s = round(time.time() - started, 2)
        result.prompt_tokens = self.llm.usage.prompt_tokens
        result.completion_tokens = self.llm.usage.completion_tokens
        result.cached_prompt_tokens = self.llm.usage.cached_prompt_tokens
        result.calls = self.llm.usage.calls
        result.cache_hits = self.llm.usage.cache_hits
        result.policy_stats = self.policy.stats()
        result.memory_stats = self.memory.stats()

        self.memory.finish_task(
            task,
            [message.to_api() for message in self.messages],
            result.as_dict(),
        )

        return result


LOOPS[ExplicitReActAgent.name] = ExplicitReActAgent


class ActOnlyAgent(ExplicitReActAgent):
    """Ablation of ExplicitReActAgent with visible reasoning removed."""

    name = "act_only"
    use_explicit_thought = False


LOOPS[ActOnlyAgent.name] = ActOnlyAgent

READ_ONLY_TOOLS = {
    "list_files",
    "read_file",
    "search_code",
    "notes_read",
    "notes_write",
}
REPRO_FILE = "test_reflexion_repro.py"


def _is_repro_pytest_command(command_str: str) -> bool:
    """Return True when the command runs pytest on the reproduction test."""
    command = command_str.split()
    is_pytest = (
        command[:1] == ["pytest"]
        or command[:3] == ["python", "-m", "pytest"]
        or command[:3] == ["python3", "-m", "pytest"]
    )
    return is_pytest and REPRO_FILE in command


def _is_valid_repro_failure(output: str) -> bool:
    """Return True when pytest executed a test case that failed (not collection/import)."""
    if f"FAILED {REPRO_FILE}::" not in output:
        return False
    bad_markers = (
        "ERROR collecting",
        "ImportError while importing test module",
        "ModuleNotFoundError",
        "SyntaxError",
        "IndentationError",
    )
    return not any(marker in output for marker in bad_markers)


class ReflexionAgent(ExplicitReActAgent):
    """ReAct agent that learns from failed attempts through self-critique."""

    name = "reflexion"

    def __init__(self, *args, **kwargs):
        self.attempts = int(kwargs.pop("attempts", 3))
        max_steps = kwargs.get("max_steps", 30)

        if self.attempts < 1:
            raise ValueError("attempts must be at least 1")

        if self.attempts > max_steps:
            raise ValueError("attempts cannot exceed max_steps")

        super().__init__(*args, **kwargs)

        # Issue-only reproduction protocol state
        self._issue_only_active = False
        self._repro_stage = "inactive"
        self._verified_repro_content: bytes | None = None

    def before_tool_call(
        self, name: str, arguments: str
    ) -> str | None:
        """Enforce the issue-only reproduction test sequence without blocking exploration."""

        if not self._issue_only_active:
            return None

        if name in READ_ONLY_TOOLS:
            return None

        data = json.loads(arguments) if arguments.strip() else {}

        if self._repro_stage == "verified":
            if name in ("write_file", "edit_file") and data.get("path") == REPRO_FILE:
                raise ValueError(
                    "The reproduction test is locked after baseline verification."
                )
            return None

        if name == "submit":
            raise ValueError(
                "Create and verify test_reflexion_repro.py on the original code before submitting."
            )

        if self._repro_stage == "create":
            if name != "write_file":
                raise ValueError(
                    "Inspect files or create test_reflexion_repro.py before editing source code."
                )
            if data.get("path") != REPRO_FILE:
                raise ValueError(
                    "Create test_reflexion_repro.py in the repository root before editing source code."
                )
            reproduction = self.tools.root / REPRO_FILE
            if reproduction.exists():
                raise ValueError(
                    "test_reflexion_repro.py already exists. Do not overwrite an existing file."
                )

        elif self._repro_stage == "baseline":
            if name != "run_command" or not _is_repro_pytest_command(data.get("command", "")):
                raise ValueError(
                    "Run pytest on test_reflexion_repro.py against the original code first."
                )

        elif self._repro_stage == "repair":
            if name in ("write_file", "edit_file"):
                if data.get("path") != REPRO_FILE:
                    raise ValueError(
                        "During repair, only modify test_reflexion_repro.py (or inspect source files)."
                    )
            elif name == "run_command":
                if not _is_repro_pytest_command(data.get("command", "")):
                    raise ValueError(
                        "During repair, only rerun pytest on test_reflexion_repro.py."
                    )
            else:
                raise ValueError(
                    "Verify the reproduction test before modifying source code."
                )

        return None

    def after_tool_call(
        self, name: str, arguments: str, tool_result: Any
    ) -> None:
        """Advance the reproduction protocol after tool execution."""

        if not self._issue_only_active or not tool_result.ok:
            return

        if self._repro_stage == "create" and name == "write_file":
            output = tool_result.output or {}

            if (
                output.get("created") is True
                and output.get("path") == REPRO_FILE
            ):
                self._repro_stage = "baseline"

        elif self._repro_stage in ("baseline", "repair") and name == "run_command":
            output = tool_result.output or {}
            exit_code = output.get("exit_code")
            command_output = output.get("output", "")

            if exit_code != 0 and _is_valid_repro_failure(command_output):
                reproduction = self.tools.root / REPRO_FILE
                self._verified_repro_content = reproduction.read_bytes()
                self._repro_stage = "verified"
            else:
                self._repro_stage = "repair"

    
    def _critique(self, task: dict, attempt: int, feedback: str) -> str:
        """Critique the previous attempt using its complete visible history."""

        history_parts = []

        for message in self.messages:
            if message.role == "assistant":
                if message.content:
                    history_parts.append(
                        f"assistant: {message.content}"
                    )

                if message.tool_calls:
                    history_parts.append(
                        "assistant tool calls: "
                        + json.dumps(
                            message.tool_calls,
                            ensure_ascii=False,
                            default=str,
                        )
                    )

            elif message.role == "tool":
                history_parts.append(
                    f"tool result: {message.content}"
                )

        visible_history = "\n".join(history_parts)

        if task.get("feedback") == "issue-only":
            extra_guidance = (
                "STRICT REQUIREMENTS FOR ISSUE-ONLY TASKS:\n"
                "1. Inspect the relevant source files first so imports and function names are exact.\n"
                "2. Create test_reflexion_repro.py in the repository root (outside tests/) with a "
                "complete, executable pytest test derived from the bug report and visible source code.\n"
                "3. Run pytest on test_reflexion_repro.py against the original code and confirm it fails.\n"
                "4. Then make the smallest supported fix in src/ and rerun both test_reflexion_repro.py "
                "and the project's test suite.\n"
                "5. Never claim success without visible test evidence.\n\n"
                "Explain what went wrong previously and provide the exact test code and ordered next actions."
            )
        else:
            extra_guidance = (
                "Focus on why the visible project checks failed, identify the root cause in src/, "
                "and list the ordered next actions to fix and verify it."
            )

        response = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are reviewing a failed software debugging attempt. "
                        "Use only visible conversation evidence. Never assume "
                        "access to hidden tests or hidden expected fixes. "
                        "Identify the exact mistakes made by the previous attempt. "
                        "Avoid repeating successful or unnecessary investigations."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task: {task['title']}\n"
                        f"Attempt: {attempt}\n\n"
                        f"Visible test feedback:\n{feedback}\n\n"
                        f"Complete previous attempt history:\n{visible_history}\n\n"
                        "Prepare a specific action plan for the next attempt.\n\n"
                        + extra_guidance
                    ),
                },
            ],
            tag=f"reflexion_critique_{attempt}",
        )

        return response.content or (
            "Create and run a reproduction test before investigating or "
            "modifying source code."
        )

        
    def _attempt_budget(self) -> list[int]:
        """Split the total step budget evenly across attempts."""
        base, remainder = divmod(self.max_steps, self.attempts)
        return [
            base + (1 if i < remainder else 0)
            for i in range(self.attempts)
        ]

    def _evaluate_attempt(
        self,
        task: dict,
        original_workspace: dict,
    ) -> tuple[bool, str]:
        """Evaluate using only checks visible to the agent."""
        if task.get("feedback") in ("failing-test", "misleading"):
            passed, output = checks._pytest(self.tools.root)
            return passed, output

        reproduction = self.tools.root / "test_reflexion_repro.py"

        if not reproduction.exists():
            return False, (
                "No temporary reproduction test was created. "
                "Create test_reflexion_repro.py in the repository root, "
                "outside the existing tests directory."
            )

        if self._verified_repro_content is None:
            return False, "The reproduction test was not verified on the original code."

        if reproduction.read_bytes() != self._verified_repro_content:
            return False, "The reproduction test was changed after verification."

        modified_workspace = checks.snapshot_workspace(self.tools.root)
        reproduction_content = reproduction.read_bytes()
        reproduction_mode = reproduction.stat().st_mode

        try:
            # Check the reproduction against the original code.
            checks.restore_workspace(self.tools.root, original_workspace)

            reproduction.parent.mkdir(parents=True, exist_ok=True)
            reproduction.write_bytes(reproduction_content)
            reproduction.chmod(reproduction_mode)

            baseline_passed, baseline_output = checks._pytest(
                self.tools.root,
                target="test_reflexion_repro.py",
            )

            if baseline_passed:
                return False, (
                    "The reproduction test passed on the original code. "
                    "It must fail before the fix.\n" + baseline_output
                )

            if not _is_valid_repro_failure(baseline_output):
                return False, (
                    "The reproduction test did not show a valid "
                    "pytest test failure (possible import, collection, "
                    "or setup error).\n"
                    + baseline_output
                )
            # Restore the agent's fix and test it again.
            checks.restore_workspace(self.tools.root, modified_workspace)

            fixed_passed, fixed_output = checks._pytest(
                self.tools.root,
                target=REPRO_FILE,
            )

            if not fixed_passed:
                return False, (
                    "The reproduction test failed after the fix.\n"
                    + fixed_output
                )

            project_passed, project_output = checks._pytest(self.tools.root)
            if not project_passed:
                return False, (
                    "Existing project tests failed after the fix.\n"
                    + project_output
                )

            return True, (
                "Reproduction verified: it failed on the original code "
                "and passed after the fix.\n" + fixed_output
            )

        finally:
            checks.restore_workspace(self.tools.root, modified_workspace)

            original_reproduction = original_workspace.get(
                "test_reflexion_repro.py"
            )

            if original_reproduction is None:
                reproduction.unlink(missing_ok=True)
            else:
                content, mode = original_reproduction
                reproduction.parent.mkdir(parents=True, exist_ok=True)
                reproduction.write_bytes(content)
                reproduction.chmod(mode)

    def run(self, task: dict) -> RunResult:
        """Run Reflexion attempts within one shared step and token budget."""
        started = time.monotonic()

        original_max_steps = self.max_steps
        original_system_prompt = self.system_prompt
        attempt_budgets = self._attempt_budget()
        original_workspace = checks.snapshot_workspace(self.tools.root)

        attempt_results = []
        visible_feedback = ""
        successful_attempt = None
        budget_exhausted = False

        try:

            for attempt_number, step_budget in enumerate(
                attempt_budgets, start=1
            ):
                self.max_steps = step_budget
                # Reset the issue-only reproduction protocol for this attempt.
                self._issue_only_active = task.get("feedback") == "issue-only"
                self._repro_stage = "create" if self._issue_only_active else "inactive"
                self._verified_repro_content = None

                attempt_system_prompt = original_system_prompt
                if task.get("feedback") == "issue-only":
                    attempt_system_prompt += (
                        "\n\nISSUE-ONLY TASK REQUIREMENTS:\n"
                        "1. Read and understand the bug report.\n"
                        "2. Create test_reflexion_repro.py in the repository "
                        "root, outside the existing tests directory.\n"
                        "3. Write a pytest reproduction test that directly "
                        "checks the behaviour described in the bug report.\n"
                        "4. Base the test assertions on the bug report and "
                        "visible source code. Do not create unrelated tests.\n"
                        "5. Run the reproduction test against the original "
                        "code before modifying source files.\n"
                        "6. Confirm that it fails because of the reported "
                        "behaviour, not because of an import or setup error.\n"
                        "7. Investigate and fix the relevant implementation "
                        "in src/.\n"
                        "8. Run the same reproduction test after the fix.\n"
                        "9. Do not modify existing project tests.\n"
                        "10. Never use hidden tests or claim success without "
                        "visible test evidence.\n"
                    )
       

                if attempt_number > 1:
                    checks.restore_workspace(
                        self.tools.root, original_workspace
                    )

                    if (
                        self.llm.usage.prompt_tokens >= self.max_prompt_tokens
                        or self._total_token_budget_exhausted()
                    ):
                        visible_feedback = (
                            "The shared token budget was exhausted."
                        )
                        budget_exhausted = True
                        break

                    critique = self._critique(
                        task, attempt_number - 1, visible_feedback
                    )

                    if self._total_token_budget_exhausted():
                        visible_feedback = (
                            "The shared total-token budget was exhausted during critique."
                        )
                        budget_exhausted = True
                        break

                    if self.llm.usage.prompt_tokens >= self.max_prompt_tokens:
                        visible_feedback = (
                        "The shared prompt-token budget was exhausted "
                        "during reflection."
                        )
                        budget_exhausted = True
                        break

                    attempt_system_prompt += (
                        "\n\nReflection from the previous attempt:\n"
                        + critique
                    )

                self.system_prompt = attempt_system_prompt

                self.tools.submitted = None
                self.llm.log({"type": "attempt_start", "attempt": attempt_number})
                result = super().run(task)
                attempt_results.append(result)

                passed, evaluator_output = self._evaluate_attempt(
                    task, original_workspace
                )

                visible_feedback = (
                    "Visible checks PASSED.\n" + evaluator_output
                    if passed
                    else "Visible checks FAILED.\n" + evaluator_output
                )

                if passed:
                    successful_attempt = attempt_number
                    break

        finally:
            self.max_steps = original_max_steps
            self.system_prompt = original_system_prompt
            self._issue_only_active = False
            self._repro_stage = "inactive"

        if not attempt_results:
            final_result = RunResult(task_id=task["id"])
            final_result.stop_reason = "token_budget"
        else:
            final_result = attempt_results[-1]

        final_result.steps = sum(r.steps for r in attempt_results)
        final_result.tool_calls = sum(r.tool_calls for r in attempt_results)
        final_result.tool_errors = sum(r.tool_errors for r in attempt_results)
        final_result.peak_context_tokens = max(
            (r.peak_context_tokens for r in attempt_results), default=0
        )
        final_result.wall_clock_s = round(time.monotonic() - started, 2)

        final_result.prompt_tokens = self.llm.usage.prompt_tokens
        final_result.completion_tokens = self.llm.usage.completion_tokens
        final_result.cached_prompt_tokens = self.llm.usage.cached_prompt_tokens
        final_result.calls = self.llm.usage.calls
        final_result.cache_hits = self.llm.usage.cache_hits


        if budget_exhausted:
            final_result.stop_reason = "token_budget"

        final_result.reflexion_attempts_used = len(attempt_results)
        final_result.reflexion_successful_attempt = successful_attempt
        final_result.reflexion_visible_feedback = visible_feedback

        return final_result

LOOPS[ReflexionAgent.name] = ReflexionAgent

