"""Lightweight, Auditable StateGraph Workflow Engine (LangGraph-style DAG + Conditional Loops).

Supports:
  - Typed dictionary/dataclass state mutation across nodes
  - Deterministic edges (`add_edge`) and conditional feedback loops (`add_conditional_edges`)
  - Strict `max_steps` circuit breaker against infinite agent loops
  - Step-by-step execution trace capture for white-box provenance & observability
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

END = "__END__"


@dataclass
class GraphStepTrace:
    step_index: int
    node_name: str
    duration_ms: float
    next_node: str


class CompiledStateGraph:
    """Executable compiled StateGraph with loop bounding and trace recording."""

    def __init__(
        self,
        entry_point: str,
        nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
        edges: Dict[str, str],
        conditional_edges: Dict[str, Callable[[Dict[str, Any]], str]],
    ):
        self.entry_point = entry_point
        self.nodes = nodes
        self.edges = edges
        self.conditional_edges = conditional_edges

    def invoke(self, initial_state: Dict[str, Any], max_steps: int = 8) -> Dict[str, Any]:
        state = dict(initial_state)
        traces: List[Dict[str, Any]] = []
        curr = self.entry_point

        for step_idx in range(1, max_steps + 1):
            if curr == END:
                break
            if curr not in self.nodes:
                raise KeyError(f"Unknown StateGraph node: '{curr}'")

            t0 = time.perf_counter()
            updates = self.nodes[curr](state) or {}
            state.update(updates)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)

            if curr in self.conditional_edges:
                nxt = self.conditional_edges[curr](state)
            elif curr in self.edges:
                nxt = self.edges[curr]
            else:
                nxt = END

            traces.append(
                {
                    "step": step_idx,
                    "node": curr,
                    "duration_ms": elapsed,
                    "next": nxt,
                }
            )
            curr = nxt
        else:
            raise RuntimeError(f"StateGraph exceeded max_steps={max_steps} circuit breaker.")

        state["_graph_trace"] = traces
        return state


class StateGraph:
    """Builder for deterministic + cyclic agentic StateGraphs."""

    def __init__(self) -> None:
        self._entry_point: str | None = None
        self._nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self._edges: Dict[str, str] = {}
        self._conditional_edges: Dict[str, Callable[[Dict[str, Any]], str]] = {}

    def add_node(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def add_conditional_edges(self, src: str, router_fn: Callable[[Dict[str, Any]], str]) -> None:
        self._conditional_edges[src] = router_fn

    def compile(self) -> CompiledStateGraph:
        if not self._entry_point:
            raise ValueError("StateGraph requires an entry_point before compile().")
        return CompiledStateGraph(
            entry_point=self._entry_point,
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
        )
