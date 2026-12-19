"""Score held-out module alignment and general risks, without calling these rescue."""
from .generation import Generation, scaffold_set
from .metrics import Score, average, cosine
from .validation import check, fields, identifiers, vector


class DiseaseGeneration(Generation):
    primary = 'heldout_module_cosine'

    def validate_query(self, q, panel):
        vector(q.get('target'), self.n)
        check(not set(identifiers(q.get('prompt_modules'))).intersection(panel),
              'prompt and held-out modules overlap')

    @staticmethod
    def measured_hit(q, measured):
        # The blinded experimental adjudication is distinct from the proxy rule below.
        return measured

    def score(self, q, row):
        fields(row, 'query_id seed status attempts', 'elapsed_ms')
        s = Score()
        top, _ = self.collect(q, row['attempts'], s)
        self.measured(q, top, s)
        usable, hits = [], []
        for x in top:
            a = x.assessment
            if not a.get('in_domain') or 'stress_risk' not in a or 'viability_risk' not in a:
                continue
            sim = cosine(q['target'], a['response'])
            if sim is None:
                continue
            usable.append((sim, a['stress_risk'], a['viability_risk']))
            if (sim >= self.p['module_threshold'] and a['stress_risk'] <= self.p['max_stress']
                    and a['viability_risk'] <= self.p['max_viability_risk']):
                hits.append(x)
        k = self.p['unique_top_k']
        s.ratio('domain_coverage', sum(bool(x.assessment.get('in_domain')) for x in top), k)
        s.ratio('joint_proxy_coverage', len(usable), k)
        sufficient = len(top) == k and len(usable) / k >= self.p['minimum_coverage']
        if not self.p['calibrated']:
            s.note('uncalibrated_evaluator')
        elif not sufficient:
            s.note('insufficient_proxy_coverage')
        if self.p['calibrated'] and sufficient:
            for i, name in enumerate(('heldout_module_cosine', 'stress_risk', 'viability_risk')):
                s.values[name] = average(row[i] for row in usable)
            s.ratio('proxy_joint_pass_rate', len(hits), len(usable))
            s.values['proxy_joint_pass_scaffolds'] = len(scaffold_set(hits))
        else:
            s.values.update(heldout_module_cosine=None, stress_risk=None, viability_risk=None,
                            proxy_joint_pass_rate=None, proxy_joint_pass_scaffolds=None)
        return s
