"""Common numerical primitives. Undefined statistics are None, never zero."""
from dataclasses import dataclass, field
from math import fsum, hypot
from statistics import mean


@dataclass
class Score:
    """One query and one seed. Keep denominators separate from macro estimates."""

    values: dict = field(default_factory=dict)
    fractions: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    audit: dict = field(default_factory=dict)

    def ratio(self, name, numerator, denominator):
        self.fractions[name] = [numerator, denominator]
        self.values[name] = numerator / denominator if denominator else None

    def note(self, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)


def average(xs):
    valid = [x for x in xs if x is not None]
    return mean(valid) if valid else None


def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def centroid(rows):
    return [mean(column) for column in zip(*rows, strict=True)]


def mse(a, b):
    return mean(x * x for x in subtract(a, b))


def cosine(a, b):
    na, nb = hypot(*a), hypot(*b)
    if min(na, nb) <= 1e-12:
        return None
    dot = fsum((x / na) * (y / nb) for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, dot))


def pearson(a, b):
    if len(a) < 2:
        return None
    ma, mb = mean(a), mean(b)
    return cosine([v - ma for v in a], [v - mb for v in b])


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    result = [None] * len(xs)
    start = 0
    while start < len(xs):
        end = start + 1
        while end < len(order) and xs[order[end]] == xs[order[start]]:
            end += 1
        for i in order[start:end]:
            result[i] = (start + 1 + end) / 2
        start = end
    return result


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def auroc(scores, hits):
    n = sum(hits)
    if n == 0 or n == len(hits):
        return None
    positive = sum(r for r, y in zip(ranks(scores), hits, strict=True) if y)
    return (positive - n * (n + 1) / 2) / (n * (len(hits) - n))


def agreement(observed, predicted):
    """Sign agreement among nonzero measured coordinates; a predicted zero misses."""
    active = [(x, y) for x, y in zip(observed, predicted, strict=True) if abs(x) > 1e-12]
    return sum((x > 0 and y > 0) or (x < 0 and y < 0) for x, y in active), len(active)
