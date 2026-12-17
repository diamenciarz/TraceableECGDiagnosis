from typing import Any, Dict
import numpy as np
from itertools import combinations

def _calculate_average_distance(indexes, offsets):
    min_L: int = min([int(len(index)-offset) for index, offset in zip(indexes, offsets)])
    # print(f"min_L: {min_L}")
    
    triple_distances = []
    for i in range(0, min_L):
        idx_pos = []
        for j in range(len(indexes)):
            idx_pos.append(indexes[j][i + offsets[j]])
        
        # If any of the positions contain two values [a, b], average them to a single value (a+b)/2 first
        for k in range(len(idx_pos)):
            if isinstance(idx_pos[k], (list, np.ndarray)) and len(idx_pos[k]) > 1:
                idx_pos[k] = np.mean(idx_pos[k])
        # Then calculate the distances between all pairs of positions and take the average
        # print(f"ST-deviation 60ms index: {idx_pos[0]}, QTc index: {idx_pos[1]}, R index: {idx_pos[2]}")
        distances = [
            abs(idx_pos[a] - idx_pos[b])
            for a, b in combinations(range(len(idx_pos)), 2)
        ]
        triple_distances.append(np.mean(distances))
    average_distance = round(np.mean(triple_distances))
    return average_distance

def _align_indexes(indexes):
    """
    Given a list of indexes, find the best offsets to align them and minimize the average distance between them.
    """
    
    offsets = list(np.zeros(len(indexes)).astype(int)) # +1 is moving a list to the left, only positive offsets are allowed

    best_offsets = offsets
    best_average_distance = _calculate_average_distance(indexes, offsets)
    # print(f"Initial offsets: {offsets}, Initial average distance: {best_average_distance}")

    # Find the best offsets to minimize the average distance
    # Increase one of the offsets by 1 and check if the average distance decreases
    improved = True
    while improved:
        improved = False
        improvement = np.zeros(len(offsets))
        average_distances = np.zeros(len(offsets))
        for i in range(len(offsets)):
            new_offsets = offsets.copy()
            new_offsets[i] += 1
            new_average_distance = _calculate_average_distance(indexes, new_offsets)
            # print(f"New offsets: {new_offsets}, New average distance: {new_average_distance}")
            
            improvement[i] = best_average_distance - new_average_distance
            average_distances[i] = new_average_distance
        
        # If any improvement is found, add 1 to the offset that gives the best improvement
        if np.any(improvement > 0):
            best_offset_index = np.argmax(improvement)
            offsets[best_offset_index] += 1
            best_average_distance = average_distances[best_offset_index]
            # print(f"Updated offsets: {offsets}, Updated average distance: {best_average_distance}")
            improved = True
            
    return offsets, best_average_distance

def _get_index_ranges(arrays):
    """
    Given a list of arrays, return the minimum and maximum values across all arrays.
    If an array is 2D, compute the min/max along axis=1 (row-wise).
    Mixed per-beat and bounding-range payloads collapse to one [lo, hi] range.
    """
    prepared = [np.asarray(arr) for arr in arrays if np.asarray(arr).size > 0]
    if not prepared:
        return np.array([], dtype=int)

    minimized_arrays = []
    maximized_arrays = []
    row_counts: list[int] = []
    for arr in prepared:
        if arr.ndim == 2:
            minimized_arrays.append(arr.min(axis=1))
            maximized_arrays.append(arr.max(axis=1))
            row_counts.append(int(arr.shape[0]))
        else:
            flat = np.atleast_1d(arr)
            minimized_arrays.append(flat)
            maximized_arrays.append(flat)
            row_counts.append(int(flat.shape[0]))

    if len(set(row_counts)) == 1:
        overall_min = np.min(np.stack(minimized_arrays), axis=0)
        overall_max = np.max(np.stack(maximized_arrays), axis=0)
        return np.stack([overall_min, overall_max], axis=1)

    samples = [
        int(item)
        for arr in prepared
        for item in np.ravel(arr)
        if np.isfinite(item)
    ]
    if not samples:
        return np.array([], dtype=int)
    lo, hi = min(samples), max(samples)
    if lo == hi:
        return np.array([lo], dtype=int)
    return np.array([[lo, hi]], dtype=int)


def _align_and_slice_with_metadata(
    values_indexes: Dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[Dict[str, tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """
    Align/slice values and indexes and return alignment metadata.

    Returns
    -------
    Tuple[dict, dict]
        - aligned dictionary keyed by input names
        - metadata with offsets and final aligned length
    """
    keys = list(values_indexes.keys())
    values = [values_indexes[k][0] for k in keys]
    indexes = [values_indexes[k][1] for k in keys]

    final_offsets, average_distance = _align_indexes(indexes)
    sliced_values = [value[offset:] for value, offset in zip(values, final_offsets)]
    sliced_indexes = [index[offset:] for index, offset in zip(indexes, final_offsets)]
    min_L = min(len(value) for value in sliced_values)

    sliced_values = [value[:min_L] for value in sliced_values]
    sliced_indexes = [index[:min_L] for index in sliced_indexes]

    aligned = {k: (v, i) for k, v, i in zip(keys, sliced_values, sliced_indexes)}
    metadata = {
        "offsets": {k: int(off) for k, off in zip(keys, final_offsets)},
        "aligned_length": int(min_L),
        "average_distance": int(average_distance),
    }
    return aligned, metadata


def _finite_int(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return int(round(number))


def _normalize_indexes(indexes: np.ndarray) -> Dict[str, Any]:
    """Normalize index arrays to a JSON-serializable points/ranges payload.

    NaN/inf entries are skipped so missing beat-aligned fiducials do not break
    serialization or frontend overlays.
    """
    arr = np.asarray(indexes)
    if arr.size == 0:
        return {"kind": "empty", "points": [], "ranges": []}

    if arr.ndim == 1:
        points = [idx for idx in (_finite_int(v) for v in arr.tolist()) if idx is not None]
        return {
            "kind": "points",
            "points": points,
            "ranges": [],
        }

    if arr.ndim == 2 and arr.shape[1] == 2:
        ranges: list[list[int]] = []
        for row in arr.tolist():
            start = _finite_int(row[0])
            end = _finite_int(row[1])
            if start is None or end is None:
                continue
            ranges.append([start, end])
        return {
            "kind": "ranges",
            "points": [],
            "ranges": ranges,
        }

    return {
        "kind": "matrix",
        "points": [],
        "ranges": [],
        "values": arr.tolist(),
    }