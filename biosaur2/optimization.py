"""Bounded deterministic local conflict selection and non-negative fitting."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import FrozenSet, Hashable, Sequence

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True)
class ConflictCandidate:
    candidate_id: str
    score: float
    raw_points: FrozenSet[Hashable]
    protected: bool = False


@dataclass(frozen=True)
class ConflictSelection:
    selected_ids: tuple[str, ...]
    objective: float
    method: str
    component_count: int


@dataclass(frozen=True)
class DeconvolutionResult:
    status: str
    coefficients: np.ndarray
    modeled: np.ndarray
    residual: np.ndarray
    condition_number: float
    intensity_conserved: bool


def _components(candidates):
    adjacency = {item.candidate_id: set() for item in candidates}
    by_id = {item.candidate_id: item for item in candidates}
    for left, right in itertools.combinations(candidates, 2):
        if left.raw_points & right.raw_points:
            adjacency[left.candidate_id].add(right.candidate_id)
            adjacency[right.candidate_id].add(left.candidate_id)
    components = []
    unseen = set(adjacency)
    while unseen:
        root = min(unseen)
        stack = [root]
        ids = []
        unseen.remove(root)
        while stack:
            current = stack.pop()
            ids.append(current)
            for neighbor in sorted(adjacency[current], reverse=True):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(([by_id[value] for value in sorted(ids)], adjacency))
    return components


def _exact_component(component, adjacency):
    best = None
    count = len(component)
    for mask in range(1 << count):
        selected = [component[index] for index in range(count) if mask & (1 << index)]
        ids = {item.candidate_id for item in selected}
        if any(adjacency[item.candidate_id] & ids for item in selected):
            continue
        if any(item.protected and item.candidate_id not in ids for item in component):
            continue
        objective = float(sum(item.score for item in selected))
        key = (objective, tuple(sorted(ids)))
        if best is None or key[0] > best[0] or (
            key[0] == best[0] and key[1] < best[1]
        ):
            best = key
    return (0.0, ()) if best is None else best


def select_conflict_candidates(
    candidates: Sequence[ConflictCandidate], *, exact_limit: int = 18
) -> ConflictSelection:
    """Select a maximum-score non-conflicting set component by component."""

    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    selected = []
    objective = 0.0
    methods = set()
    components = _components(candidates)
    for component, adjacency in components:
        if len(component) <= exact_limit:
            score, ids = _exact_component(component, adjacency)
            methods.add("exact")
        else:
            methods.add("greedy")
            ordered = sorted(
                component,
                key=lambda item: (
                    not item.protected,
                    -item.score,
                    item.candidate_id,
                ),
            )
            ids_list = []
            blocked = set()
            score = 0.0
            for item in ordered:
                if item.candidate_id in blocked:
                    continue
                ids_list.append(item.candidate_id)
                score += item.score
                blocked.update(adjacency[item.candidate_id])
            ids = tuple(sorted(ids_list))
        selected.extend(ids)
        objective += score
    return ConflictSelection(
        tuple(sorted(selected)),
        objective,
        "+".join(sorted(methods)) if methods else "empty",
        len(components),
    )


def nonnegative_deconvolution(
    design,
    observed,
    *,
    condition_max: float = 1e8,
    conservation_tolerance: float = 1e-8,
) -> DeconvolutionResult:
    """Fit identifiable non-negative local components without duplicating signal."""

    matrix = np.asarray(design, dtype=np.float64)
    signal = np.asarray(observed, dtype=np.float64)
    if matrix.ndim != 2 or signal.ndim != 1 or matrix.shape[0] != signal.size:
        raise ValueError("design rows must match the observed vector")
    if np.any(matrix < 0) or np.any(signal < 0) or not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(signal)):
        raise ValueError("deconvolution inputs must be finite and nonnegative")
    if matrix.shape[1] == 0:
        return DeconvolutionResult(
            "no_components", np.empty(0), np.zeros_like(signal), signal.copy(), np.inf, True
        )
    n_rows, n_cols = matrix.shape
    if n_cols == 1:
        col0 = matrix[:, 0]
        g00 = float(np.dot(col0, col0))
        if g00 <= 0.0 or not np.isfinite(g00) or 1.0 > condition_max:
            return DeconvolutionResult(
                "unidentifiable",
                np.zeros(1, dtype=np.float64),
                np.zeros_like(signal),
                signal.copy(),
                np.inf,
                True,
            )
        c0 = max(0.0, float(np.dot(col0, signal)) / g00)
        coefficients = np.array([c0], dtype=np.float64)
        modeled = col0 * c0
        residual = signal - modeled
        conserved = bool(
            np.sum(modeled) <= np.sum(signal) * (1.0 + conservation_tolerance)
            and np.all(modeled >= -conservation_tolerance)
        )
        return DeconvolutionResult(
            "accepted" if conserved else "intensity_conservation_failed",
            coefficients,
            modeled,
            residual,
            1.0,
            conserved,
        )
    if n_cols == 2:
        col0 = matrix[:, 0]
        col1 = matrix[:, 1]
        g00 = float(np.dot(col0, col0))
        g01 = float(np.dot(col0, col1))
        g11 = float(np.dot(col1, col1))
        tr = g00 + g11
        diff = g00 - g11
        disc = float(np.hypot(diff, 2.0 * g01))
        lam_max = 0.5 * (tr + disc)
        det = g00 * g11 - g01 * g01
        lam_min = max(0.0, det / lam_max) if lam_max > 0.0 else 0.0
        s1 = float(np.sqrt(lam_max))
        s2 = float(np.sqrt(lam_min))
        condition = s1 / s2 if s2 > 0.0 else np.inf
        rank_tol = s1 * max(n_rows, 2) * np.finfo(np.float64).eps
        if s2 <= rank_tol or not np.isfinite(condition) or condition > condition_max or det <= 0.0:
            return DeconvolutionResult(
                "unidentifiable",
                np.zeros(2, dtype=np.float64),
                np.zeros_like(signal),
                signal.copy(),
                condition,
                True,
            )
        b0 = float(np.dot(col0, signal))
        b1 = float(np.dot(col1, signal))
        u0 = (g11 * b0 - g01 * b1) / det
        u1 = (-g01 * b0 + g00 * b1) / det
        if u0 >= 0.0 and u1 >= 0.0:
            c0, c1 = u0, u1
        else:
            c0, c1, best_obj = 0.0, 0.0, 0.0
            if g00 > 0.0:
                x0 = max(0.0, b0 / g00)
                obj0 = g00 * x0 * x0 - 2.0 * b0 * x0
                if obj0 < best_obj:
                    c0, c1, best_obj = x0, 0.0, obj0
            if g11 > 0.0:
                x1 = max(0.0, b1 / g11)
                obj1 = g11 * x1 * x1 - 2.0 * b1 * x1
                if obj1 < best_obj:
                    c0, c1 = 0.0, x1
        coefficients = np.array([c0, c1], dtype=np.float64)
        modeled = col0 * c0 + col1 * c1
        residual = signal - modeled
        conserved = bool(
            np.sum(modeled) <= np.sum(signal) * (1.0 + conservation_tolerance)
            and np.all(modeled >= -conservation_tolerance)
        )
        return DeconvolutionResult(
            "accepted" if conserved else "intensity_conservation_failed",
            coefficients,
            modeled,
            residual,
            condition,
            conserved,
        )
    condition = float(np.linalg.cond(matrix))
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < matrix.shape[1] or not np.isfinite(condition) or condition > condition_max:
        return DeconvolutionResult(
            "unidentifiable",
            np.zeros(matrix.shape[1], dtype=np.float64),
            np.zeros_like(signal),
            signal.copy(),
            condition,
            True,
        )
    coefficients, _residual_norm = nnls(matrix, signal)
    modeled = matrix @ coefficients
    residual = signal - modeled
    conserved = bool(
        np.sum(modeled) <= np.sum(signal) * (1.0 + conservation_tolerance)
        and np.all(modeled >= -conservation_tolerance)
    )
    status = "accepted" if conserved else "intensity_conservation_failed"
    return DeconvolutionResult(
        status, coefficients, modeled, residual, condition, conserved
    )
