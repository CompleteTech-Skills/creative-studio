"""Summarize explicit probabilities against independently reviewed outcomes.

This module does not obtain probabilities or review outcomes. Callers must supply
independently reviewed outcomes and keep fixture and real evaluations in separate
calls. Analyzer confidence placeholders are not probabilities. A missing explicit
probability or unknown outcome is withheld from the scored denominator.
"""
import math

MAX_OBSERVATIONS = 10000
MAX_CATEGORY_LENGTH = 256


def calibration_metrics(observations, *, evaluation_kind):
    """Return overall and per-category probability statistics.

    Each observation is a dict with category, probability (0..1 or None for
    uncalibrated), and outcome (True, False or None for unknown). Unknown and
    uncalibrated counts overlap when both fields are None. Rates are None when
    no observations are scored. The evaluation_kind must be 'fixture' or 'real';
    callers are responsible for the provenance of that designation and review.
    """
    if evaluation_kind not in ('fixture', 'real'):
        raise ValueError('evaluation_kind must be fixture or real')
    if not isinstance(observations, list) or len(observations) > MAX_OBSERVATIONS:
        raise ValueError('observations must be a bounded list')

    groups = {}
    for item in observations:
        if not isinstance(item, dict) or not {'category', 'probability', 'outcome'} <= item.keys():
            raise ValueError('observation requires category, probability and outcome')
        category, probability, outcome = item['category'], item['probability'], item['outcome']
        if not isinstance(category, str) or not category.strip() or len(category) > MAX_CATEGORY_LENGTH:
            raise ValueError('category must be a nonempty bounded string')
        if probability is not None and (type(probability) not in (int, float)
                                        or not 0 <= probability <= 1
                                        or not math.isfinite(probability)):
            raise ValueError('probability must be finite and between 0 and 1, or None')
        if outcome is not None and type(outcome) is not bool:
            raise ValueError('outcome must be a reviewed boolean or None')
        groups.setdefault(category, []).append((probability, outcome))

    def summarize(items):
        scored = [(p, o) for p, o in items if p is not None and o is not None]
        n = len(scored)
        return {
            'observation_count': len(items),
            'sample_count': n,
            'unknown_outcome_count': sum(o is None for _, o in items),
            'uncalibrated_count': sum(p is None for p, _ in items),
            'mean_probability': math.fsum(sorted(p for p, _ in scored)) / n if n else None,
            'observed_accuracy': sum(o for _, o in scored) / n if n else None,
            'mean_squared_probability_error': math.fsum(sorted((p - int(o)) ** 2 for p, o in scored)) / n if n else None,
        }

    return {'evaluation_kind': evaluation_kind,
            'overall': summarize([item for values in groups.values() for item in values]),
            'by_category': {category: summarize(groups[category]) for category in sorted(groups)}}
