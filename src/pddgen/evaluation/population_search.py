"""Replay the chronological search ledger without using measurements for ranking."""
from math import hypot, sqrt

from .generation import Generation, scaffold_set
from .metrics import Score
from .validation import fields, vector


class PopulationSearch(Generation):
    primary = 'measured_hit_scaffolds'

    def validate_query(self, q, panel):
        vector(q.get('target'), self.n)

    def distance_hit(self, q, response):
        errors = [abs(x - y) for x, y in zip(q['target'], response, strict=True)]
        distance = hypot(*(sqrt(w) * e / s for e, w, s in
                           zip(errors, self.p['weights'], self.p['scales'], strict=True)))
        within = all(t is None or e <= t for e, t in zip(errors, self.p['tolerances'], strict=True))
        return distance, within and distance <= self.p['epsilon']

    def measured_hit(self, q, measured):
        return self.distance_hit(q, measured)[1]

    def score(self, q, row):
        fields(row, 'query_id seed status attempts', 'elapsed_ms')
        s = Score()
        top, pool = self.collect(q, row['attempts'], s)
        distances = {x.parent: self.distance_hit(q, x.attempt['prediction']) for x in pool}
        hits = [x for x in pool if distances[x.parent][1]]
        chosen = [x for x in top if distances[x.parent][1]]
        s.ratio('predicted_pool_hit_rate', len(hits), len(pool))
        s.ratio('predicted_selected_hit_rate', len(chosen), len(top))
        s.ratio('predicted_hit_yield_per_attempt', len(hits), self.p['attempts_per_query'])
        s.values.update(predicted_hit_scaffolds=len(scaffold_set(hits)) if pool else None,
                        predicted_selected_hit_scaffolds=len(scaffold_set(chosen)) if top else None,
                        best_predicted_distance=min((x[0] for x in distances.values()), default=None),
                        calls_to_first_predicted_hit=hits[0].cost if hits else None,
                        attempts_to_first_predicted_hit=hits[0].attempt['attempt_id'] if hits else None,
                        found_predicted_hit=int(bool(hits)) if pool else None)
        if not pool:
            s.note('no_scored_parent')
        elif not hits:
            s.note('no_predicted_hit_within_budget')
        elif not chosen:
            s.note('predicted_hits_lost_at_selection')
        self.measured(q, top, s)
        return s
