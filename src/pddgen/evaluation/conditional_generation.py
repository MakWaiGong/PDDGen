"""Contrast true and context-matched permuted generation with the same evaluator."""
from .generation import Generation
from .metrics import Score, average, cosine
from .validation import check, fields, text, vector


class ConditionalGeneration(Generation):
    primary = 'conditional_gain'

    def validate_query(self, q, panel):
        vector(q.get('target'), self.n)
        text(q.get('parent_id'))
        text(q.get('signal_bin'))
        if q.get('mismatch_id') is not None:
            other = self.queries.get(text(q['mismatch_id']))
            check(other is not None and other.get('parent_id') != q['parent_id'] and
                  other.get('context_id') == q['context_id'] and other.get('signal_bin') == q['signal_bin'],
                  'invalid matched permutation')

    def contrast(self, q, other, top, result):
        diffs = []
        for x in top:
            a = x.assessment
            if not a.get('in_domain') or other is None:
                continue
            target = cosine(a['response'], q['target'])
            mismatch = cosine(a['response'], other['target'])
            if target is not None and mismatch is not None:
                diffs.append(target - mismatch)
        k = self.p['unique_top_k']
        result.ratio('domain_coverage', sum(bool(x.assessment.get('in_domain')) for x in top), k)
        result.ratio('contrast_coverage', len(diffs), k)
        if not self.p['calibrated']:
            result.note('uncalibrated_evaluator')
        elif len(top) < k or len(diffs) / k < self.p['minimum_coverage']:
            result.note('insufficient_proxy_coverage')
        else:
            return average(diffs)
        return None

    def score(self, q, row):
        base = 'query_id seed status attempts'
        other = self.queries.get(q.get('mismatch_id'))
        fields(row, base + (' permuted_attempts mismatch_id' if other else ''), 'elapsed_ms')
        s = Score()
        top, _ = self.collect(q, row['attempts'], s)
        positive = self.contrast(q, other, top, s)
        negative = None
        if other is None:
            s.note('no_matched_permutation')
        else:
            check(row['mismatch_id'] == q['mismatch_id'], 'permuted query ID mismatch')
            control = Score()
            neg_top, _ = self.collect(q, row['permuted_attempts'], control)
            negative = self.contrast(q, other, neg_top, control)
            s.audit['permuted'] = control.audit
            s.values.update({'permuted_' + k: v for k, v in control.values.items()})
            s.fractions.update({'permuted_' + k: v for k, v in control.fractions.items()})
            s.reasons.extend('permuted_' + r for r in control.reasons)
        s.values.update(true_contrast=positive, permuted_contrast=negative,
                        conditional_gain=positive - negative if None not in (positive, negative) else None)
        return s
