"""
Evolutionary metrics computed on a per-generation series.
"""
import math
from typing import List


def calculate_metric(values: List[float], metric: str) -> float:
    """
    Compute an evolutionary metric from generation-by-generation shapeVals_mean values.
    Args:
        values: List of shapeVals_mean values, one per generation (sorted by generation)
        metric: One of 'Endpoint position', 'Net change', 'Stability', 'Range', 'Convergence'
    
    Returns:
        Computed metric value
    """
    if not values:
        return 0.0
    
    if metric == 'Endpoint position':
        # Maximum over the last three generations
        return max(values[-3:])
    
    elif metric == 'Net change':
        # last minus first
        return values[-1] - values[0]
    
    elif metric == 'Stability':
        # Standard deviation of last 5 generation values (population SD, not sample)
        tail = values[-5:]
        if len(tail) < 2:
            return 0
        mean = sum(tail) / len(tail)
        variance = sum((v - mean) ** 2 for v in tail) / len(tail)  # Population variance (N, not N-1)
        return math.sqrt(variance)
    
    elif metric == 'Range':
        # Max - Min across all values
        return max(values) - min(values)
    
    elif metric == 'Convergence':
        # First generation (1-based) at which the value reaches 90% of its maximum
        max_val = max(values)
        if max_val == 0:
            return 1
        threshold = max_val * 0.90
        for i, v in enumerate(values):
            if v >= threshold:
                return i + 1
        return len(values) + 1  # threshold never reached (all-negative series)
    
    else:
        raise ValueError(f"Unknown metric: {metric}")


