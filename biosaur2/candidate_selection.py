"""Deterministic isotope-candidate conflict selection helpers."""

from __future__ import annotations

import logging

import numpy as np

from .cutils import checking_cos_correlation_for_carbon, get_and_calc_apex_intensity_and_scan
from .external_weak import append_rejected_candidate, remember_reject_snapshot
from .parallel import run_process_tasks

logger = logging.getLogger(__name__)


def candidate_hill_ids(candidate):
    return tuple(sorted(
        [int(candidate['monoisotope hill idx'])]
        + [int(value['isotope_hill_idx']) for value in candidate['isotopes']]
    ))


def candidate_conflict_key(candidate, hills_dict):
    mono_index = int(candidate['monoisotope idx'])
    _, apex_intensity, _ = get_and_calc_apex_intensity_and_scan(
        hills_dict, mono_index
    )
    mass_errors = [abs(float(value['mass_diff_ppm'])) for value in candidate['isotopes']]
    mean_absolute_error = float(np.mean(mass_errors)) if mass_errors else float('inf')
    isotope_count = int(candidate['nIsotopes'])
    isotope_cosine = float(candidate['cos_cor_isotopes'])
    return (
        -(isotope_count + isotope_cosine), -isotope_count, -isotope_cosine,
        -float(apex_intensity), mean_absolute_error, float(candidate['hill_mz_1']),
        int(candidate['charge']), candidate_hill_ids(candidate),
    )


def final_feature_key(candidate, hills_dict, rt_dict, data_start_id):
    mono_index = int(candidate['monoisotope idx'])
    _, _, apex_scan = get_and_calc_apex_intensity_and_scan(hills_dict, mono_index)
    apex_rt = (
        float(hills_dict['rtApex'][mono_index])
        if rt_dict is False else float(rt_dict[apex_scan + data_start_id])
    )
    return (
        float(candidate['hill_mz_1']), apex_rt, int(candidate['charge']),
        int(candidate['monoisotope hill idx']), candidate_hill_ids(candidate),
    )


def select_nonconflicting_isotope_candidates(
    ready, hills_dict, rt_dict, data_start_id, rejected_sink=None
):
    ready_final = []
    ready_set = set()
    original_by_candidate = {}
    if not ready:
        logger.info('No isotope clusters remained after smart mass accuracy filtering.')

    def conflict_key(candidate):
        return candidate_conflict_key(candidate, hills_dict)

    pending = sorted(ready, key=conflict_key)
    cur_isotopes = pending[0]['nIsotopes'] if pending else 0
    head = 0
    while head < len(pending):
        candidate = pending[head]
        if candidate['nIsotopes'] < cur_isotopes:
            cur_isotopes = candidate['nIsotopes']
            pending = sorted(pending[head:], key=conflict_key)
            head = 0
            candidate = pending[head]

        mono_hill = candidate['monoisotope hill idx']
        if mono_hill not in ready_set:
            isotopes = candidate['isotopes']
            if not any(isotope['isotope_hill_idx'] in ready_set for isotope in isotopes):
                ready_final.append(candidate)
                original_by_candidate.pop(id(candidate), None)
                ready_set.add(mono_hill)
                ready_set.update(isotope['isotope_hill_idx'] for isotope in isotopes)
                head += 1
                continue

            remaining = []
            for isotope in isotopes:
                if isotope['isotope_hill_idx'] in ready_set:
                    break
                remaining.append(isotope)
            if remaining:
                if rejected_sink is not None:
                    remember_reject_snapshot(original_by_candidate, candidate)
                theoretical, experimental = candidate['intensity_array_for_cos_corr']
                isotope_count = len(remaining) + 1
                theoretical = theoretical[:isotope_count]
                experimental = experimental[:isotope_count]
                cosine, _passed = checking_cos_correlation_for_carbon(
                    theoretical, experimental, 0.6
                )
                if cosine:
                    candidate['cos_cor_isotopes'] = cosine
                    candidate['isotopes'] = remaining
                    candidate['nIsotopes'] = isotope_count
                    candidate['intensity_array_for_cos_corr'] = [theoretical, experimental]
                    # Re-rank the shortened envelope with the remaining candidates.
                    continue

        append_rejected_candidate(rejected_sink, original_by_candidate, candidate)
        head += 1
    ready_final.sort(key=lambda candidate: final_feature_key(candidate, hills_dict, rt_dict, data_start_id))
    logger.info('Number of detected isotope clusters: %d', len(ready_final))
    return ready_set, ready_final


def _candidate_component_indexes(ready):
    parent = list(range(len(ready)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    first_by_hill = {}
    for index, candidate in enumerate(ready):
        for hill_id in candidate_hill_ids(candidate):
            union(first_by_hill.setdefault(hill_id, index), index)
    components = {}
    for index in range(len(ready)):
        components.setdefault(find(index), []).append(index)
    return tuple(sorted(components.values(), key=lambda values: values[0]))


def _select_component_task(candidates, hills_dict, rt_dict, data_start_id):
    return select_nonconflicting_isotope_candidates(
        candidates, hills_dict, rt_dict, data_start_id
    )


def select_nonconflicting_isotope_candidates_parallel(
    ready, hills_dict, rt_dict, data_start_id, workers
):
    """Select independent hill-ID components then deterministically merge."""
    components = _candidate_component_indexes(ready)
    if len(components) <= 1:
        return select_nonconflicting_isotope_candidates(
            ready, hills_dict, rt_dict, data_start_id
        )
    batches = [[] for _ in range(min(int(workers), len(components)))]
    loads = [0] * len(batches)
    for component in sorted(components, key=len, reverse=True):
        target = min(range(len(batches)), key=lambda index: loads[index])
        batches[target].append(component)
        loads[target] += len(component)
    tasks = [(
        [ready[index] for component in sorted(batch, key=lambda values: values[0]) for index in component],
        hills_dict, rt_dict, data_start_id,
    ) for batch in batches]
    ready_set = set()
    ready_final = []
    for component_set, component_final in run_process_tasks(_select_component_task, tasks):
        ready_set.update(component_set)
        ready_final.extend(component_final)
    ready_final.sort(key=lambda candidate: final_feature_key(candidate, hills_dict, rt_dict, data_start_id))
    logger.info('Number of detected isotope clusters: %d', len(ready_final))
    return ready_set, ready_final
