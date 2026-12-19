"""Retrospective selective sensitivity enrichment; never a disease-rescue claim."""
from collections import defaultdict

from .metrics import Score, auroc, spearman
from .ranking import FixedLibrary
from .validation import boolean, check, number, text


class DiseaseScreening(FixedLibrary):
    primary = 'enrichment_at_k'

    def validate_query(self, q):
        text(q.get('endpoint_source'))
        check(q.get('evidence_type') == 'independent_sensitivity', 'expected independent sensitivity')

    def validate_candidate(self, item):
        boolean(item.get('exclude', False))
        if item.get('selectivity') is not None:
            number(item['selectivity'])
        text(item.get('viability_stratum'))

    def eligible(self, q, item):
        return not item.get('exclude', False)

    def summarize(self, ranked, k):
        s = Score()
        threshold = self.p['sensitivity_threshold']
        labeled = [(i, score, x['selectivity']) for i, (x, score) in enumerate(ranked)
                   if x.get('selectivity') is not None]
        top = [v for i, _, v in labeled if i < k]
        s.ratio('label_coverage', len(labeled), len(ranked))
        s.ratio('label_coverage_at_k', len(top), k)
        s.values.update(enrichment_at_k=None, hit_rate_at_k=None, library_hit_rate=None,
                        selectivity_spearman=None, sensitivity_auroc=None)
        if len(ranked) < k or min(s.values['label_coverage'], s.values['label_coverage_at_k']) < self.p['minimum_coverage']:
            s.note('insufficient_sensitivity_coverage')
            return s
        hits = [v >= threshold for _, _, v in labeled]
        s.ratio('hit_rate_at_k', sum(v >= threshold for v in top), len(top))
        s.ratio('library_hit_rate', sum(hits), len(hits))
        if any(hits):
            s.values['enrichment_at_k'] = s.values['hit_rate_at_k'] / s.values['library_hit_rate']
        else:
            s.note('zero_library_prevalence')
        scores = [score for _, score, _ in labeled]
        s.values.update(selectivity_spearman=spearman(scores, [v for _, _, v in labeled]),
                        sensitivity_auroc=auroc(scores, hits))
        return s

    def score(self, q, row):
        s = Score()
        ranked = self.ranked(q, row, s)
        k = self.p['unique_top_k']
        overall = self.summarize(ranked, k)
        overall.audit.update(s.audit)
        overall.values.update(s.values)
        overall.fractions.update(s.fractions)
        overall.reasons.extend(s.reasons)
        strata = defaultdict(list)
        for item, score in ranked:
            strata[item['viability_stratum']].append((item, score))
        for name, subset in strata.items():
            within = self.summarize(subset, k)
            prefix = f'stratum:{name}:'
            overall.values.update({prefix + key: v for key, v in within.values.items()})
            overall.fractions.update({prefix + key: v for key, v in within.fractions.items()})
            overall.audit.setdefault('strata', {})[name] = within.reasons
        return overall
