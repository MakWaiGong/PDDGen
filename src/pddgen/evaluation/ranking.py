"""Common fixed-library contract. Scores, not endpoint labels, determine the order."""
from .validation import check, fields, number, sequence, text


class FixedLibrary:
    def __init__(self, p, truth, queries):
        self.n = len(truth['panel'])
        self.p = p
        self.libraries = {}
        for qid, q in queries.items():
            self.validate_query(q)
            library = {}
            for item in sequence(q.get('library')):
                check(isinstance(item, dict), 'invalid library record')
                parent = text(item.get('parent_id'))
                check(parent not in library, 'duplicate library parent')
                check(item.get('context_id') == q['context_id'], 'library context mismatch')
                self.validate_candidate(item)
                library[parent] = item
            self.libraries[qid] = library

    def ranked(self, q, row, result):
        fields(row, 'query_id seed status scores', 'elapsed_ms')
        scores = row['scores']
        library = self.libraries[q['query_id']]
        eligible = {key for key, item in library.items() if self.eligible(q, item)}
        # Accept a full pre-mask ranking or an exactly prefiltered one. Never a subset.
        check(isinstance(scores, dict) and (scores.keys() == library.keys() or scores.keys() == eligible),
              'score IDs do not match the fixed library')
        for value in scores.values():
            number(value)
        sign = 1 if self.p['score_direction'] == 'higher' else -1
        order = sorted(eligible, key=lambda key: (-sign * scores[key], key))
        k = self.p['unique_top_k']
        result.audit.update(library_size=len(library), excluded=len(library) - len(order),
                            eligible=len(order), selected=min(k, len(order)))
        result.ratio('top_k_fill', min(k, len(order)), k)
        if len(order) < k:
            result.note('insufficient_eligible_library')
        return [(library[key], sign * scores[key]) for key in order]
