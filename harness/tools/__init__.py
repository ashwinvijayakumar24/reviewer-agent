"""The tool layer: what the model is actually offered, and how it is described.

``harness/loop.py`` declares ``ToolboxPort`` -- ``catalogue()`` and
``invoke(ToolCall)`` -- and deliberately says nothing about how a tool layer
gets from a JSON blob of arguments to a ``Domain`` port. That gap is this
package, and it is where three claims of this repo are either earned or lost:

1. **A malformed call must never crash the run.** The loop hands ``invoke`` a
   ``dict`` that came out of a language model. Unpacking it with ``**arguments``
   turns a hallucinated parameter name into a ``TypeError``, which is a harness
   crash attributed to the agent. Everything is validated *before* the port is
   touched -- see ``Toolbox._validate``.

2. **Every error message is a prompt.** ``ports.ToolError`` messages are shown
   to the model verbatim by the loop. So each one here names the offending
   argument, states the expected shape, and suggests the next call. There are no
   tracebacks anywhere in this package by construction: the only exception type
   that leaves ``invoke`` is ``ToolError``.

3. **Response size is a design parameter, not an accident.** Observations are
   token-counted by ``harness/context.py`` and are the bucket that grows; a tool
   that returns a dumped dataclass repr is a tool that causes compaction. So
   responses are compact rendered text, tools that can say more or less take a
   ``format`` enum whose *cheap* option is the default, and every response goes
   through a token cap that truncates **visibly** (``Toolbox._cap``).

This module holds the small description-and-schema datatypes rather than
``registry.py`` because the four tool modules need them and ``registry.py``
imports those four modules. Keeping the datatypes upstream of both is what
stops the import cycle; there is no other reason for the split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

__all__ = [
    "DESCRIPTION_VERSIONS",
    "Param",
    "ToolDescription",
    "ToolSpec",
    "Toolbox",
    "catalogue_token_report",
]

#: The two description sets shipped for the A/B. See ``registry.Toolbox``.
DESCRIPTION_VERSIONS = ("v1", "v2")


@dataclass(frozen=True)
class Param:
    """One tool parameter, in the terms a provider's function-calling API wants.

    ``json_type`` is the JSON Schema spelling (``"string"``/``"integer"``) and
    not a Python type, because it is emitted into the catalogue verbatim and a
    translation table between the two would be one more place for the schema and
    the validator to disagree. They must not disagree: the schema is what the
    model is told, and the validator is what is enforced.
    """

    name: str
    json_type: str
    required: bool = False
    default: Any = None
    enum: tuple[str, ...] | None = None
    minimum: int | None = None
    maximum: int | None = None

    def shape(self) -> str:
        """One-line human/model-readable spelling, used inside error messages.

        Errors quote this rather than the JSON schema because a model reading
        ``k (integer, optional, default 5, 1..20)`` needs one glance, and a model
        reading a nested schema fragment needs a parse.
        """
        bits = [self.json_type]
        bits.append("required" if self.required else "optional")
        if not self.required and self.default is not None:
            bits.append(f"default {self.default!r}")
        if self.enum:
            bits.append("one of " + ", ".join(repr(v) for v in self.enum))
        if self.minimum is not None or self.maximum is not None:
            bits.append(f"{self.minimum if self.minimum is not None else '-inf'}"
                        f"..{self.maximum if self.maximum is not None else 'inf'}")
        return f"{self.name} ({', '.join(bits)})"


@dataclass(frozen=True)
class ToolDescription:
    """The prose half of a tool schema, for one description version.

    Split out from ``ToolSpec`` because it is the *only* thing that varies
    between the ``v1`` and ``v2`` arms of the description A/B. Holding it in its
    own object is what lets that experiment hold everything else -- names,
    parameters, validation, rendering, truncation -- exactly fixed, which is the
    difference between an A/B and two different toolboxes.
    """

    summary: str
    params: Mapping[str, str]


@dataclass(frozen=True)
class ToolSpec:
    """One namespaced tool: its parameters, its handler, its two descriptions.

    ``handler`` takes the bound ``Domain`` and ``draft_id`` plus already-validated
    keyword arguments, and returns either a rendered string or ``[]``. The empty
    list is not an oversight -- see ``literature.search`` -- it is how a tool says
    "no results" through the loop's no-result channel instead of its error one.
    """

    name: str
    params: tuple[Param, ...]
    handler: Callable[..., Any]
    descriptions: Mapping[str, ToolDescription]
    more_hint: str
    """What to tell the model when a response had to be truncated: the concrete
    call that retrieves the part that was cut. A truncation marker without this
    tells the model something is missing and gives it no way to act."""

    def param(self, name: str) -> Param | None:
        for param in self.params:
            if param.name == name:
                return param
        return None

    def signature_hint(self) -> str:
        """``lit.search(query (string, required), k (integer, optional...))``."""
        return f"{self.name}({', '.join(p.shape() for p in self.params)})"


from harness.tools.registry import Toolbox, catalogue_token_report  # noqa: E402
