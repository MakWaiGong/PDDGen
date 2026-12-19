"""Independent measured-profile retrieval, distinct from original-drug recovery."""
from .metrics import Score, agreement, average, cosine
from .ranking import FixedLibrary
from .validation import check, identifiers, text, vector


class PhenotypeRetrieval(FixedLibrary):
    @property
    def primary(self):
        return ('original_hit_at_k' if self.p['retrieval_mode'] == 'original_diagnostic'
                else 'measured_cosine_at_k')

    def validate_query(self, q):
        text(q.get('parent_id'))
        text(q.get('replicate_group'))
        vector(q.get('target'), self.n)
        identifiers(q.get('moa', []), True)

    def validate_candidate(self, item):
        text(item.get('replicate_group'))
        identifiers(item.get('moa', []), True)
        if item.get('response') is not None:
            check(item.get('evidence_type') == 'independent_measurement',
                  'retrieval requires independent measurements')
            text(item.get('endpoint_source'))
            vector(item['response'], self.n)

    def eligible(self, q, item):
        return (item['replicate_group'] != q['replicate_group'] and
                (self.p['retrieval_mode'] == 'original_diagnostic' or
                 item['parent_id'] != q['parent_id']))

    def score(self, q, row):
        result = Score()
        library = [item for item, _ in self.ranked(q, row, result)]
        k = self.p['unique_top_k']
        top = library[:k]
        if self.p['retrieval_mode'] == 'original_diagnostic':
            position = next((i for i, x in enumerate(library, 1)
                             if x['parent_id'] == q['parent_id']), None)
            check(position is not None, 'diagnostic library lacks original parent')
            result.values.update(original_hit_at_k=int(position <= k), reciprocal_rank=1 / position)
            return result
        similarities, directions = [], []
        for x in top:
            if x.get('response') is None:
                continue
            sim = cosine(q['target'], x['response'])
            if sim is not None:
                similarities.append(sim)
                a, b = agreement(q['target'], x['response'])
                directions.append(a / b if b else None)
        result.ratio('response_coverage_at_k', len(similarities), k)
        sufficient = len(top) == k and len(similarities) / k >= self.p['minimum_coverage']
        if not sufficient:
            result.note('insufficient_independent_responses')
        result.values.update(measured_cosine_at_k=average(similarities) if sufficient else None,
                             sign_agreement_at_k=average(directions) if sufficient else None)
        labels = set(q.get('moa', []))
        relevant = [bool(labels.intersection(x.get('moa', []))) for x in library]
        labeled = sum(bool(x.get('moa')) for x in library)
        result.ratio('moa_label_coverage', labeled, len(library))
        result.ratio('moa_recall_at_k', sum(relevant[:k]), sum(relevant))
        result.values['moa_hit_at_k'] = int(any(relevant[:k])) if any(relevant) else None
        if not any(relevant):
            result.note('no_labeled_relevant_parent')
        return result
