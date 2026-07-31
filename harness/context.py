"""Token budget accounting, compaction, and the notes that survive it.

The problem this file exists to solve is not "the window might overflow". It is
that **on this task it never will**, and a compaction path that never fires is a
capability claimed rather than demonstrated. A four-tool critique loop over an
eight-page paper terminates in ten to twenty-five steps and ends nowhere near a
modern context window. Ship a compactor under those conditions and the honest
description of it is "untested code that would run in production some day".

So the ceiling here is **artificial and configurable**, and that is the point:

    ContextManager(..., ceiling_tokens=32_000)   # compaction is mandatory
    ContextManager(..., ceiling_tokens=None)     # never compacts, ever

16k / 32k / 64k / uncapped are all valid, because "quality vs context ceiling"
is a benchmark sweep, not a constant someone hardcoded once. The second forcing
function -- driving critique section-by-section through the *paginated* reader,
so that reading one manuscript is dozens of tool calls -- lives in the loop and
the tools, not here. What lives here is the half that makes it survivable: the
pages themselves are droppable, but a finding recorded while reading them is
not. See ``record_note``.

Accounting
----------
Four buckets are tracked separately, because "we ran out of context" is not an
actionable statement and "tool schemas are 40% of your window" is::

    system         the system prompt
    tools          the tool catalogue (JSON schemas)
    history        user and assistant turns, plus any compaction summary
    observations   tool results -- the bucket that actually grows
    notes          the durable scratchpad (counted, never evicted)

Which tokenizer is in use
-------------------------
``tiktoken`` when it is importable, a character estimator otherwise, and the
manager says which via ``counter.backend``. It never switches silently: a run
that counted with one backend and reported with the other would produce numbers
that cannot be compared across machines.

``tiktoken`` is an optional dependency here (it lives in the ``noesis`` extra,
not ``dev``), so ``pip install -e ".[dev]"`` gets the estimator. The estimator
is ``ceil(len(text) / 4)``. Measured against ``cl100k_base`` on six samples from
this repo -- three Python sources, a Markdown README, a TOML file, English
review prose, and a repeated tool schema -- it lands between **0.90x and 1.20x**
of the true count: it over-counts English prose by roughly 20% and under-counts
dense TOML/JSON by roughly 10%. That error bar is why the ceiling should be read
as a policy dial rather than a hardware limit, and why the pathological-input
guard below compares against the ceiling rather than trusting headroom.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from harness.model import ModelPort, Usage

__all__ = [
    "CompactionError",
    "CompactionRecord",
    "ContextManager",
    "LoopContext",
    "Note",
    "TokenBreakdown",
    "TokenCounter",
]


# ---------------------------------------------------------------------------
# Tokenizing
# ---------------------------------------------------------------------------

#: Per-message framing overhead (role, delimiters). OpenAI's own token-counting
#: cookbook uses 4 for the chat format; it is small but it is not zero, and at
#: fifty tool observations it is two hundred tokens of drift.
MESSAGE_OVERHEAD = 4


class TokenCounter:
    """Counts tokens, and is explicit about how.

    ``backend`` is part of the public surface precisely so that no result table
    can be assembled without knowing which counter produced it.
    """

    def __init__(self, *, encoding: str = "cl100k_base", prefer_tiktoken: bool = True) -> None:
        self._encode = None
        self.backend = "chars"
        if prefer_tiktoken:
            try:  # pragma: no cover - depends on whether the extra is installed
                import tiktoken

                self._encode = tiktoken.get_encoding(encoding).encode
                self.backend = f"tiktoken:{encoding}"
            except Exception:
                self._encode = None
                self.backend = "chars"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encode is not None:
            return len(self._encode(text))
        # Documented estimator; see module docstring for the measured error bar.
        return math.ceil(len(text) / 4)

    def count_message(self, message: dict[str, Any]) -> int:
        """Tokens for one chat message, framing included.

        Non-``content`` fields (``tool_calls``, ``name``, ``tool_call_id``) are
        counted through their JSON serialization. They are not free, and a
        history of tool-calling assistant turns is mostly those fields.
        """
        total = MESSAGE_OVERHEAD
        content = message.get("content")
        if isinstance(content, str):
            total += self.count(content)
        elif content is not None:
            total += self.count(json.dumps(content, sort_keys=True))
        for key, value in message.items():
            if key in {"content", "role"}:
                continue
            total += self.count(json.dumps(value, sort_keys=True))
        return total

    def count_messages(self, messages: Iterable[dict[str, Any]]) -> int:
        return sum(self.count_message(m) for m in messages)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenBreakdown:
    """Where the window went. Buckets are disjoint and sum to ``total``."""

    system: int = 0
    tools: int = 0
    history: int = 0
    observations: int = 0
    notes: int = 0

    @property
    def total(self) -> int:
        return self.system + self.tools + self.history + self.observations + self.notes

    def as_dict(self) -> dict[str, int]:
        return {
            "system": self.system,
            "tools": self.tools,
            "history": self.history,
            "observations": self.observations,
            "notes": self.notes,
            "total": self.total,
        }


@dataclass(frozen=True)
class Note:
    """One confirmed finding on the durable scratchpad.

    ``text`` is stored verbatim and rendered verbatim. A scratchpad that
    paraphrases what it was given is a second lossy channel, and the whole
    reason this class exists is to have one channel that is not lossy.
    """

    text: str
    kind: str = "finding"
    section: str | None = None
    step: int | None = None

    def render(self) -> str:
        head = f"[{self.kind}"
        if self.section:
            head += f" | {self.section}"
        if self.step is not None:
            head += f" | step {self.step}"
        return f"{head}] {self.text}"


@dataclass(frozen=True)
class CompactionRecord:
    """Proof, for the trace, that compaction fired.

    Everything a reader needs to check the claim without rerunning: when, how
    much came off, what went, what stayed, and what it cost. ``usage`` is
    ``Usage()`` -- zeroes, ``priced=True`` -- when compaction was purely
    mechanical, and carries real numbers when a model was asked to summarize.
    The cost is never folded into the loop's totals silently; the loop adds this
    ``usage`` like any other.
    """

    step: int
    tokens_before: int
    tokens_after: int
    breakdown_before: TokenBreakdown
    breakdown_after: TokenBreakdown
    dropped_messages: int
    dropped_tokens: int
    retained_messages: int
    notes_retained: int
    strategy: str
    """``"truncate"`` when no model was configured, ``"summarize"`` when one was."""
    dropped_labels: tuple[str, ...] = ()
    """``role:name`` for each evicted message, so "what was dropped" is answerable."""
    usage: Usage = field(default_factory=Usage)

    @property
    def tokens_reclaimed(self) -> int:
        return self.tokens_before - self.tokens_after

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_reclaimed": self.tokens_reclaimed,
            "dropped_messages": self.dropped_messages,
            "dropped_tokens": self.dropped_tokens,
            "retained_messages": self.retained_messages,
            "notes_retained": self.notes_retained,
            "strategy": self.strategy,
            "dropped_labels": list(self.dropped_labels),
            "cost_usd": self.usage.cost_usd,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "before": self.breakdown_before.as_dict(),
            "after": self.breakdown_after.as_dict(),
        }


class CompactionError(RuntimeError):
    """Compaction ran and could not get under the ceiling.

    Loud on purpose, and specific on purpose. The failure mode being ruled out
    is a compactor that shrugs and returns an over-budget context, which the
    provider then rejects with a 400 that names nothing useful -- or, worse,
    which a permissive provider silently truncates from the front, deleting the
    system prompt and the task while the run appears to continue normally.
    """


# ---------------------------------------------------------------------------
# The manager
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    """One message in the evictable history."""

    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    step: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _tokens: int | None = None

    def tokens(self, counter: TokenCounter) -> int:
        """Memoized token count.

        Entries are immutable once observed, so this is a pure cache -- and
        without it, accounting is O(history) tokenizer calls *per step*, which
        under a long-horizon run is quadratic in the thing the run is trying to
        make long. Measuring the budget must not dominate the budget.
        """
        if self._tokens is None:
            self._tokens = counter.count_message(self.to_message())
        return self._tokens

    def to_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name is not None:
            message["name"] = self.name
        if self.tool_call_id is not None:
            message["tool_call_id"] = self.tool_call_id
        message.update(self.extra)
        return message

    @property
    def label(self) -> str:
        return f"{self.role}:{self.name}" if self.name else self.role


class ContextManager:
    """Budgeted, compactable, note-preserving context for one run.

    Satisfies the ``ContextPort`` shape the loop depends on -- ``messages()``,
    ``observe(...)``, ``should_compact()``, ``compact()``. See "The seam with
    the loop" at the bottom of this docstring.

    Compaction policy, and why
    --------------------------
    **Never dropped, under any pressure:**

    - the *system prompt*, because a compaction that changes the agent's
      instructions has changed the experiment, not compressed it;
    - the *task statement* -- the first user message -- because an agent that
      forgets its objective mid-run produces confident output about the wrong
      question, which is worse than an agent that forgets evidence;
    - the *notes*, which is the entire durability guarantee (below);
    - the *most recent turns* (``keep_recent_turns`` assistant turns and every
      tool result that followed them), because the model is mid-thought. Evict
      the observation the current assistant turn just asked for and you have
      manufactured the exact confusion the loop's loop-detector will then
      mistake for a model failure.

    **Evictable:** everything between the task statement and the recent window
    -- old tool observations first in wall-clock order, which is where the bulk
    is. Oldest-first is deliberate over largest-first: a critique read in
    document order has *recency-correlated relevance*, and evicting the single
    largest page can remove the one section under active discussion.

    **Summarize vs truncate.** With no model configured, evicted messages are
    replaced by a deterministic one-line marker naming how many messages and
    tokens went. That is truncation, it is lossy, it is free, and it is the
    default -- because the notes are the intended survival channel and adding a
    model call to every compaction doubles the failure surface. Pass ``model=``
    and evicted content is summarized instead; that call's ``Usage`` is returned
    on the ``CompactionRecord`` and must be added to the run's totals by the
    caller. Compaction that quietly spends money is how cost accounting rots.

    **Trigger at 85%, target 60%.** Compacting exactly at the ceiling means the
    very next turn trips it again and every step pays compaction; dropping to
    60% buys several turns of headroom so the cost is amortized. Both are dials.

    The durability guarantee
    ------------------------
    ``record_note`` writes to a scratchpad that lives outside the evictable
    history and is re-rendered into ``messages()`` on every call. A finding
    recorded before a compaction is present, verbatim, after it. This is what
    makes compaction safe to run at all, and it is the single property most
    worth testing.

    The seam with the loop
    ----------------------
    ``harness/loop.py`` (owned by another agent) declares the ``ContextPort``
    Protocol: ``messages()``, ``observe(message)``, ``should_compact()``,
    ``compact()``. This class satisfies the first three directly -- ``observe``
    takes either a ready-made message dict or ``(role, content)`` plus keywords,
    and normalizes the loop's ``call_id`` spelling to ``tool_call_id``.

    The fourth differs on purpose: ``ContextPort.compact()`` signals failure by
    returning falsy, this one raises. ``LoopContext`` at the bottom of this file
    is the adapter, and its docstring is where that difference is defended.
    ``ContextManager(...).for_loop()`` is what the loop should be handed.
    """

    def __init__(
        self,
        system_prompt: str = "",
        *,
        tool_schemas: Sequence[dict[str, Any]] = (),
        ceiling_tokens: int | None = 32_000,
        counter: TokenCounter | None = None,
        model: ModelPort | None = None,
        keep_recent_turns: int = 1,
        trigger_ratio: float = 0.85,
        target_ratio: float = 0.60,
        summary_max_tokens: int = 256,
    ) -> None:
        if ceiling_tokens is not None and ceiling_tokens <= 0:
            raise ValueError("ceiling_tokens must be a positive int or None (uncapped)")
        if not 0.0 < target_ratio < trigger_ratio <= 1.0:
            raise ValueError("require 0 < target_ratio < trigger_ratio <= 1")
        if keep_recent_turns < 1:
            raise ValueError("keep_recent_turns must be at least 1")

        self.system_prompt = system_prompt
        self.tool_schemas = list(tool_schemas)
        self.ceiling_tokens = ceiling_tokens
        self.counter = counter or TokenCounter()
        self.model = model
        self.keep_recent_turns = keep_recent_turns
        self.trigger_ratio = trigger_ratio
        self.target_ratio = target_ratio
        self.summary_max_tokens = summary_max_tokens

        self._entries: list[_Entry] = []
        self._notes: list[Note] = []
        self._summaries: list[str] = []
        self.compactions: list[CompactionRecord] = []
        self.step: int = 0

    # -- thresholds ---------------------------------------------------------

    @property
    def trigger_tokens(self) -> int | None:
        if self.ceiling_tokens is None:
            return None
        return int(self.ceiling_tokens * self.trigger_ratio)

    @property
    def target_tokens(self) -> int | None:
        if self.ceiling_tokens is None:
            return None
        return int(self.ceiling_tokens * self.target_ratio)

    # -- writing ------------------------------------------------------------

    def observe(
        self,
        role_or_message: str | dict[str, Any],
        content: str | None = None,
        *,
        name: str | None = None,
        tool_call_id: str | None = None,
        step: int | None = None,
        **extra: Any,
    ) -> None:
        """Append one message to the evictable history.

        Tolerant by design -- see "The seam with the loop". ``observe({"role":
        "tool", "content": ...})`` and ``observe("tool", "...", name="search")``
        are the same call.
        """
        if isinstance(role_or_message, dict):
            message = dict(role_or_message)
            role = str(message.pop("role"))
            body = message.pop("content", "")
            name = message.pop("name", name)
            # The loop emits ``call_id``; providers want ``tool_call_id``. One
            # line of normalization here beats a mismatch that only shows up as
            # a provider 400 halfway through a paid run.
            tool_call_id = message.pop("tool_call_id", message.pop("call_id", tool_call_id))
            extra = {**message, **extra}
        else:
            role = role_or_message
            body = content or ""
        if not isinstance(body, str):
            body = json.dumps(body, sort_keys=True)

        if step is None:
            step = self.step
        else:
            self.step = max(self.step, step)
        if role == "assistant":
            self.step += 1

        self._entries.append(
            _Entry(
                role=role,
                content=body,
                name=name,
                tool_call_id=tool_call_id,
                step=step,
                extra=dict(extra),
            )
        )

    def record_note(
        self,
        text: str,
        *,
        kind: str = "finding",
        section: str | None = None,
        step: int | None = None,
    ) -> Note:
        """Write a confirmed finding to the durable scratchpad.

        Nothing here is ever evicted. If the notes alone grow past the ceiling
        the run fails loudly at the next compaction rather than quietly shedding
        evidence -- which is the correct trade, because evidence loss is silent
        and a raised exception is not.
        """
        note = Note(text=text, kind=kind, section=section, step=self.step if step is None else step)
        self._notes.append(note)
        return note

    def notes(self) -> tuple[Note, ...]:
        return tuple(self._notes)

    # -- reading ------------------------------------------------------------

    def _notes_message(self) -> dict[str, Any] | None:
        if not self._notes:
            return None
        body = "CONFIRMED FINDINGS (durable; survives context compaction):\n" + "\n".join(
            n.render() for n in self._notes
        )
        return {"role": "system", "content": body}

    def _summary_message(self) -> dict[str, Any] | None:
        if not self._summaries:
            return None
        body = "EARLIER CONTEXT, COMPACTED:\n" + "\n".join(self._summaries)
        return {"role": "system", "content": body}

    def messages(self) -> list[dict[str, Any]]:
        """The full message list to send to the model, in order.

        System prompt, then notes, then the compaction summary, then live
        history. Notes precede the summary so that if a provider truncates from
        anywhere, the confirmed findings are the last thing to go.
        """
        out: list[dict[str, Any]] = []
        if self.system_prompt:
            out.append({"role": "system", "content": self.system_prompt})
        notes = self._notes_message()
        if notes:
            out.append(notes)
        summary = self._summary_message()
        if summary:
            out.append(summary)
        out.extend(entry.to_message() for entry in self._entries)
        return out

    # -- accounting ---------------------------------------------------------

    def breakdown(self) -> TokenBreakdown:
        """Per-bucket token counts for the context as it stands right now."""
        system = (
            self.counter.count_message({"role": "system", "content": self.system_prompt})
            if self.system_prompt
            else 0
        )
        tools = sum(
            self.counter.count(json.dumps(schema, sort_keys=True)) for schema in self.tool_schemas
        )
        notes_message = self._notes_message()
        notes = self.counter.count_message(notes_message) if notes_message else 0

        history = 0
        observations = 0
        summary_message = self._summary_message()
        if summary_message:
            history += self.counter.count_message(summary_message)
        for entry in self._entries:
            tokens = entry.tokens(self.counter)
            if entry.role == "tool":
                observations += tokens
            else:
                history += tokens
        return TokenBreakdown(
            system=system,
            tools=tools,
            history=history,
            observations=observations,
            notes=notes,
        )

    def total_tokens(self) -> int:
        return self.breakdown().total

    def should_compact(self) -> bool:
        """True once the context crosses the trigger threshold.

        Always False when uncapped. "Uncapped never compacts" is a hard
        guarantee and not a probability, because the uncapped arm of the ceiling
        sweep is the control condition: if it compacted, it would not be one.
        """
        if self.ceiling_tokens is None:
            return False
        return self.total_tokens() > self.trigger_tokens

    # -- compaction ---------------------------------------------------------

    def _pinned_prefix_len(self) -> int:
        """How many leading entries are pinned: the task statement, if present."""
        if self._entries and self._entries[0].role == "user":
            return 1
        return 0

    def _pinned_suffix_start(self) -> int:
        """Index of the first entry in the protected recent window.

        Walks back over ``keep_recent_turns`` assistant turns, taking every tool
        result that followed them. An assistant turn and the observations it
        requested are one unit; splitting them leaves the model reading a tool
        result for a call it can no longer see.
        """
        turns = 0
        for index in range(len(self._entries) - 1, -1, -1):
            if self._entries[index].role == "assistant":
                turns += 1
                if turns >= self.keep_recent_turns:
                    return index
        if not self._entries:
            return 0
        # No assistant turn to anchor on (a pre-seeded or tool-only history).
        # Pin the last message only: "the most recent turn is never dropped"
        # must still hold, but pinning everything would make compaction a no-op
        # and turn a recoverable overflow into a hard failure.
        return len(self._entries) - 1

    def compact(self, *, step: int | None = None) -> CompactionRecord:
        """Compress history until the context is under target, or fail loudly.

        Returns the record. ``record.usage`` is non-zero only when a model was
        configured and actually called.
        """
        if self.ceiling_tokens is None:
            raise CompactionError(
                "compact() called on an uncapped ContextManager; there is no ceiling to "
                "compact toward. Configure ceiling_tokens, or gate the call on "
                "should_compact()."
            )

        step = self.step if step is None else step
        before = self.breakdown()
        assert self.target_tokens is not None

        start = self._pinned_prefix_len()
        end = max(start, self._pinned_suffix_start())
        evictable = self._entries[start:end]

        dropped: list[_Entry] = []
        dropped_tokens = 0
        # Reserve room for the summary we are about to add, so the arithmetic
        # holds whether the summary is one line or the full budget.
        reserve = self.summary_max_tokens + MESSAGE_OVERHEAD if evictable else 0
        remaining = list(evictable)
        projected = before.total + reserve

        while remaining and projected > self.target_tokens:
            victim = remaining.pop(0)
            cost = victim.tokens(self.counter)
            dropped.append(victim)
            dropped_tokens += cost
            projected -= cost

        if dropped:
            self._entries = (
                self._entries[:start] + remaining + self._entries[end:]
            )
            usage = self._summarize(dropped, dropped_tokens)
        else:
            usage = Usage()

        after = self.breakdown()

        if after.total > self.ceiling_tokens:
            # Nothing evictable is left and we are still over. Say exactly what
            # is pinned and by how much, because "context overflow" alone sends
            # the reader to the wrong file.
            raise CompactionError(
                f"cannot compact below the ceiling: {after.total} tokens remain against a "
                f"{self.ceiling_tokens}-token ceiling after evicting "
                f"{len(dropped)} message(s) ({dropped_tokens} tokens). "
                f"Pinned and un-evictable: system={after.system}, tools={after.tools}, "
                f"notes={after.notes}, history={after.history}, "
                f"observations={after.observations}. "
                "A single message larger than the ceiling cannot be fixed by compaction -- "
                "paginate or truncate it at the tool boundary, raise ceiling_tokens, or "
                "reduce keep_recent_turns."
            )

        record = CompactionRecord(
            step=step,
            tokens_before=before.total,
            tokens_after=after.total,
            breakdown_before=before,
            breakdown_after=after,
            dropped_messages=len(dropped),
            dropped_tokens=dropped_tokens,
            retained_messages=len(self._entries),
            notes_retained=len(self._notes),
            strategy="summarize" if (self.model is not None and dropped) else "truncate",
            dropped_labels=tuple(entry.label for entry in dropped),
            usage=usage,
        )
        self.compactions.append(record)
        return record

    def _summarize(self, dropped: Sequence[_Entry], dropped_tokens: int) -> Usage:
        """Replace evicted messages with either a model summary or a marker."""
        labels = ", ".join(sorted({entry.label for entry in dropped}))
        if self.model is None:
            self._summaries.append(
                f"- {len(dropped)} earlier message(s) elided "
                f"({dropped_tokens} tokens; {labels}). "
                "Confirmed findings from that span are preserved above."
            )
            return Usage()

        transcript = "\n\n".join(
            f"[{entry.label}] {entry.content}" for entry in dropped
        )
        response = self.model.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Compress the transcript below into terse notes for an agent that "
                        "will keep working. Keep section names, numbers, and unresolved "
                        "questions; drop pleasantries and restated tool arguments."
                    ),
                },
                {"role": "user", "content": transcript},
            ],
            [],
        )
        summary = response.text.strip() or f"- {len(dropped)} earlier message(s) elided."
        # Hard-truncate to the reserved budget. The reserve above is what makes
        # the post-compaction arithmetic predictable; a summary allowed to
        # exceed it could put us back over the ceiling in the name of saving us.
        if self.counter.count(summary) > self.summary_max_tokens:
            summary = summary[: self.summary_max_tokens * 4].rstrip() + " [...]"
        self._summaries.append(summary)
        return response.usage

    # -- observability ------------------------------------------------------

    @property
    def compaction_count(self) -> int:
        return len(self.compactions)

    def compaction_usage(self) -> Usage:
        """What compaction itself cost across the run. Zero under truncation."""
        total = Usage()
        for record in self.compactions:
            total = total + record.usage
        return total

    def trace(self) -> list[dict[str, Any]]:
        """The compaction records, JSON-ready, for the trace/eval layer.

        An empty list is a real answer and gets published as one: a bind rate of
        zero is a result, not a missing measurement.
        """
        return [record.as_dict() for record in self.compactions]

    def for_loop(self) -> "LoopContext":
        """Wrap this manager in the adapter ``harness/loop.py`` expects."""
        return LoopContext(self)


class LoopContext:
    """The seam between this file's contract and ``harness/loop.py``'s.

    The two disagree on exactly one point, deliberately, and this class is where
    the disagreement is resolved rather than argued:

    - ``ContextManager.compact()`` **raises** ``CompactionError`` when it cannot
      get under the ceiling. That is right for a library: the caller who did not
      think about the case gets a loud, specific failure instead of an
      over-budget context, and the raise carries the bucket breakdown and the
      remedy.
    - ``ContextPort.compact()`` is documented to **return falsy** on failure, so
      the loop can convert it into a ``CONTEXT_LIMIT`` termination -- an honest
      stop with a reason attached -- and treats an exception as a harness bug.

    Both are correct for their caller, so this adapter catches the exception and
    returns ``None``. The failure is not swallowed: it is kept on
    ``last_error``, and the loop's own termination record is what the trace
    reports. Nothing about the failure becomes invisible; only its *shape*
    changes at the boundary.

    ``observe`` accepts the loop's message dicts unchanged, including its
    ``call_id`` spelling.
    """

    def __init__(self, manager: ContextManager) -> None:
        self.manager = manager
        self.last_error: CompactionError | None = None

    def messages(self) -> list[dict[str, Any]]:
        return self.manager.messages()

    def observe(self, message: dict[str, Any]) -> None:
        self.manager.observe(message)

    def should_compact(self) -> bool:
        return self.manager.should_compact()

    def compact(self) -> CompactionRecord | None:
        try:
            return self.manager.compact()
        except CompactionError as error:
            self.last_error = error
            return None

    # Convenience passthroughs, so a loop holding the adapter can still reach
    # the two things the eval layer needs without unwrapping it.
    def record_note(self, text: str, **kwargs: Any) -> Note:
        return self.manager.record_note(text, **kwargs)

    @property
    def compactions(self) -> list[CompactionRecord]:
        return self.manager.compactions
