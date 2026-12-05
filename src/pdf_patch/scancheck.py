"""Scan edit gate (R40, owned by implementer B). Tranche-1 base stub.

`check` compares a scan edit's source window with the re-decoded result against source-derived invariants
(DESIGN-R40-FINAL M5). This stub exists so writer code can call the final signature from the start; it
checks nothing and says so in `Verdict.unchecked`. Implementer B replaces the body. It must never import
tools/acceptance or a product writer.
"""
from __future__ import annotations

from .scan_types import EditPlan, Verdict, Window


def check(before: Window, after: Window, plan: EditPlan) -> Verdict:
    """Return the gate verdict for one scan operation."""
    return Verdict(ok=True, failures=(), retry_knob=None, unchecked=("all",))
