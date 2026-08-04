"""Append-only hypothesis ledger.

The ledger lives on disk, not in a model's context (D18). Two reasons:

  1. Context rot. Ten iterations of dialogue and the loop starts reviving
     hypotheses it already killed, or forgets the question it started with.
  2. Auditability. An append-only log of who died, when, and to what evidence
     is the actual deliverable. A summary a model wrote about its own reasoning
     is not.

Every mutation is a new line. Nothing is ever rewritten, so a run can be
resumed, replayed, or diffed after the fact.

Python stdlib only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator

from .slots import Falsifier, falsifier_from_dict, falsifier_to_dict, key_repr


class Status(str, Enum):
    ACTIVE = "active"              # in the running
    KILLED = "killed"              # falsifier fired; dead by evidence
    CONFIRMED = "confirmed"        # met the confirmation bar
    UNMEASURABLE = "unmeasurable"  # needs a signal the log does not carry
    UNTESTED = "untested"          # falsifier cannot separate cases from controls
    REJECTED = "rejected"          # never admitted (duplicate / unrunnable)


@dataclass
class Hypothesis:
    id: str
    claim: str
    falsifier: Falsifier | None
    code_anchor: str = ""              # "wash.c:412 (E_IE)"
    guard_confidence: str = "high"     # inherited from the extractor
    status: Status = Status.ACTIVE
    born_iter: int = 0
    killed_by: str = ""
    group: str = "root"                # which case group this belongs to
    origin: str = "static"             # static | generated | defect_history
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "claim": self.claim,
            "falsifier": falsifier_to_dict(self.falsifier) if self.falsifier else None,
            "code_anchor": self.code_anchor,
            "guard_confidence": self.guard_confidence,
            "status": self.status.value,
            "born_iter": self.born_iter,
            "killed_by": self.killed_by,
            "group": self.group,
            "origin": self.origin,
            "notes": self.notes,
        }
        return d

    @staticmethod
    def from_dict(d: dict) -> "Hypothesis":
        return Hypothesis(
            id=d["id"],
            claim=d["claim"],
            falsifier=falsifier_from_dict(d["falsifier"]) if d.get("falsifier") else None,
            code_anchor=d.get("code_anchor", ""),
            guard_confidence=d.get("guard_confidence", "high"),
            status=Status(d.get("status", "active")),
            born_iter=d.get("born_iter", 0),
            killed_by=d.get("killed_by", ""),
            group=d.get("group", "root"),
            origin=d.get("origin", "static"),
            notes=d.get("notes", {}),
        )


class Ledger:
    """Append-only JSONL store with an in-memory projection."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.hypotheses: dict[str, Hypothesis] = {}
        self.events: list[dict] = []
        self._seq = 0
        if self.path.exists():
            self._replay()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- persistence

    def _append(self, event: dict) -> None:
        event["ts"] = time.time()
        event["seq"] = self._seq
        self._seq += 1
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        self.events.append(event)

    def _replay(self) -> None:
        """Rebuild state from the log. Resume is free because nothing is mutated."""
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                self.events.append(ev)
                self._seq = max(self._seq, ev.get("seq", 0) + 1)
                kind = ev.get("kind")
                if kind == "admit":
                    h = Hypothesis.from_dict(ev["hypothesis"])
                    self.hypotheses[h.id] = h
                elif kind == "status" and ev["id"] in self.hypotheses:
                    h = self.hypotheses[ev["id"]]
                    h.status = Status(ev["status"])
                    h.killed_by = ev.get("killed_by", h.killed_by)
                elif kind == "regroup" and ev["id"] in self.hypotheses:
                    self.hypotheses[ev["id"]].group = ev["group"]

    # ------------------------------------------------------------------ writes

    def next_id(self, prefix: str = "H") -> str:
        return f"{prefix}-{len(self.hypotheses) + 1:03d}"

    def admit(self, h: Hypothesis) -> Hypothesis:
        if h.id in self.hypotheses:
            raise ValueError(f"hypothesis {h.id} already in ledger")
        self.hypotheses[h.id] = h
        self._append({"kind": "admit", "hypothesis": h.to_dict(),
                      "fkey": key_repr(h.falsifier.key()) if h.falsifier else None})
        return h

    def reject(self, claim: str, reason: str, duplicate_of: str | None = None) -> None:
        """Record a proposal that never entered. Rejections are data too --
        a generator producing 90% duplicates is a measurable fact."""
        self._append({"kind": "reject", "claim": claim, "reason": reason,
                      "duplicate_of": duplicate_of})

    def set_status(self, hid: str, status: Status, killed_by: str = "") -> None:
        h = self.hypotheses[hid]
        h.status, h.killed_by = status, killed_by
        self._append({"kind": "status", "id": hid, "status": status.value,
                      "killed_by": killed_by})

    def regroup(self, hid: str, group: str) -> None:
        self.hypotheses[hid].group = group
        self._append({"kind": "regroup", "id": hid, "group": group})

    def note(self, kind: str, **payload) -> None:
        self._append({"kind": kind, **payload})

    # ------------------------------------------------------------------- reads

    def active(self, group: str | None = None) -> list[Hypothesis]:
        return [
            h for h in self.hypotheses.values()
            if h.status is Status.ACTIVE and (group is None or h.group == group)
        ]

    def by_status(self, status: Status) -> list[Hypothesis]:
        return [h for h in self.hypotheses.values() if h.status is status]

    def falsifier_map(self, group: str | None = None) -> dict[str, Falsifier]:
        return {
            h.id: h.falsifier
            for h in self.hypotheses.values()
            if h.falsifier and (group is None or h.group == group)
        }

    def groups(self) -> list[str]:
        return sorted({h.group for h in self.hypotheses.values()})

    def progress_measure(self, group: str | None = None) -> int:
        """The number that MUST strictly decrease each iteration.

        Active candidates plus unresolved undecided conditions. Note that newly
        generated hypotheses increase it -- that is deliberate. Counting
        generation as progress lets a weak generator livelock the loop forever
        by emitting filler.
        """
        act = self.active(group)
        undecided = sum(len(h.notes.get("undecided_columns", [])) for h in act)
        return len(act) + undecided

    def rejection_rate(self) -> float:
        """Share of proposals that never entered. A proxy for generator quality."""
        rejects = sum(1 for e in self.events if e.get("kind") == "reject")
        admits = sum(1 for e in self.events if e.get("kind") == "admit")
        total = rejects + admits
        return rejects / total if total else 0.0
