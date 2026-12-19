"""Offline generation ledger. Never trust novelty, hit flags or identities from a model."""
from collections import Counter
from dataclasses import dataclass

from .chemistry import (describe_smiles, frechet_distance, internal_diversity,
                        rdkit_version, tanimoto)
from .metrics import Score
from .validation import (BINDINGS, PROXY, boolean, check, fields, integer, probability,
                         sequence, text, validate_link, vector)


def scaffold_set(items):
    return {x.structure['scaffold_id'] for x in items if x.structure['scaffold_id'] is not None}


def fingerprint(value):
    bits = [integer(x) for x in sequence(value)]
    check(len(set(bits)) == len(bits), 'duplicate fingerprint bit')
    return bits


@dataclass
class Candidate:
    structure: dict
    assessment: dict
    attempt: dict
    cost: int

    @property
    def parent(self):
        return self.structure['parent_id']


class Generation:
    """One immutable evaluation-side registry shared across runs and seeds."""

    def __init__(self, p, truth, queries, assessments, tokens):
        self.p, self.queries = p, queries
        self.n = len(truth['panel'])
        self.training = {x['parent_id']: x['scaffold_id'] for x in truth['training']}
        self.seen_scaffolds = set(self.training.values()) - {None}
        self.registered = {}
        self.results = {}
        self.cache = {}
        self.chemnet = {}
        self.reference = truth.get('fcd_reference')
        self._load_assessments(assessments, tokens)
        for q in queries.values():
            if 'reference_fingerprint' in q:
                fingerprint(q['reference_fingerprint'])
            self.validate_query(q, truth['panel'])

    def _load_assessments(self, a, tokens):
        fields(a, 'task chemistry_version results ' + BINDINGS,
               'registry evaluator_sha256 measurement_source chemnet_sha256 chemnet')
        validate_link(a, tokens, self.p)
        check(a['chemistry_version'] == self.p['chemistry_version'], 'chemistry version mismatch')
        if self.p['chemistry'] == 'rdkit':
            check(rdkit_version() == a['chemistry_version'], 'installed RDKit version mismatch')
            check('registry' not in a, 'cannot override RDKit with a registry')
        else:
            self.cache = a.get('registry')
            check(isinstance(self.cache, dict), 'expected chemistry registry')
            for raw, desc in self.cache.items():
                check(isinstance(raw, str), 'invalid registry key')
                if desc is None:
                    continue  # Explicitly checked and invalid, not merely absent.
                check(raw.strip(), 'empty raw structure')
                fields(desc, 'parent_id scaffold_id fingerprint')
                parent = text(desc['parent_id'])
                if desc['scaffold_id'] is not None:
                    text(desc['scaffold_id'])
                fingerprint(desc['fingerprint'])
                check(self.registered.setdefault(parent, desc) == desc, 'conflicting parent descriptors')
                self._check_scaffold(desc)
        if self.reference is not None:
            check(a.get('chemnet_sha256') == self.p['chemnet_sha256'], 'ChemNet version mismatch')
            self.chemnet = a.get('chemnet')
            check(isinstance(self.chemnet, dict), 'missing ChemNet features')
            ref = sequence(self.reference)
            dim = len(sequence(ref[0]))
            for vec in ref:
                vector(vec, dim)
            for vec in self.chemnet.values():
                vector(vec, dim)
        else:
            check(not {'chemnet', 'chemnet_sha256'}.intersection(a), 'unexpected ChemNet features')
        check(a.get('evaluator_sha256') == self.p.get('evaluator_sha256'), 'evaluator mismatch')
        task = self.p['task']
        for item in sequence(a['results'], True):
            optional = 'response in_domain' if task in PROXY else ''
            if task == 'disease_generation':
                optional += ' stress_risk viability_risk'
            if task != 'conditional_generation':
                optional += ' measured'
            fields(item, 'query_id parent_id', optional)
            key = text(item['query_id']), text(item['parent_id'])
            check(key[0] in self.queries and key not in self.results, 'unknown or duplicate assessment')
            if self.p['chemistry'] == 'registry':
                check(key[1] in self.registered, 'assessment parent absent from registry')
            if 'response' in item:
                vector(item['response'], self.n)
                boolean(item.get('in_domain'))
            elif 'in_domain' in item:
                check(boolean(item['in_domain']) is False, 'in-domain result has no response')
            for risk in ('stress_risk', 'viability_risk'):
                if risk in item:
                    probability(item[risk])
            if 'measured' in item:
                text(a.get('measurement_source'), 'independent measurement source')
                if task == 'population_search':
                    vector(item['measured'], self.n)
                else:
                    boolean(item['measured'])
            self.results[key] = item

    def _check_scaffold(self, desc):
        if desc['parent_id'] in self.training:
            check(self.training[desc['parent_id']] == desc['scaffold_id'], 'training scaffold mismatch')

    def describe(self, raw):
        check(isinstance(raw, str), 'raw_output must be a string')
        if raw not in self.cache:
            check(self.p['chemistry'] == 'rdkit', 'unverified raw_output: missing registry entry')
            self.cache[raw] = describe_smiles(raw)
            if self.cache[raw] is not None:
                self._check_scaffold(self.cache[raw])
        return self.cache[raw]

    def collect(self, q, attempts, result):
        """Charge every call, including failures. Cut the list before looking up truth."""
        n, k = self.p['attempts_per_query'], self.p['unique_top_k']
        check(len(sequence(attempts)) == n, 'expected exactly N attempts including failures')
        valid = calls = 0
        unique, ranked, scored = {}, {}, {}
        failures = Counter()
        search = self.p['task'] == 'population_search'
        for pos, attempt in enumerate(attempts, 1):
            fields(attempt, 'attempt_id status score_calls', 'raw_output rank prediction failure_code')
            check(integer(attempt['attempt_id']) == pos, 'attempt_id must be consecutive from 1')
            calls += integer(attempt['score_calls'])
            check(calls <= self.p['scoring_calls_per_query'], 'scoring budget exceeded')
            status = attempt['status']
            check(status in ('ok', 'invalid', 'decode_failed', 'timeout', 'filtered',
                             'score_failed', 'duplicate'), 'unknown attempt status')
            rank = attempt.get('rank')
            if rank is not None:
                check(integer(rank, 1) not in ranked and status == 'ok', 'duplicate or invalid rank')
            if 'failure_code' in attempt:
                text(attempt['failure_code'])
                check(status != 'ok', 'failure on successful candidate')
            if 'prediction' in attempt:
                check(search and status == 'ok', 'prediction only allowed for scored search attempts')
            if status != 'ok':
                failures[status] += 1
            raw = attempt.get('raw_output')
            if status in ('decode_failed', 'timeout') and raw is None:
                continue
            desc = self.describe(raw)
            if desc is None:
                check(status in ('invalid', 'decode_failed', 'timeout'), 'invalid structure marked usable')
                continue
            check(status not in ('invalid', 'decode_failed'), 'valid structure marked invalid')
            valid += 1
            parent = desc['parent_id']
            if status == 'duplicate':
                check(parent in unique, 'duplicate before first occurrence')
            item = Candidate(desc, self.results.get((q['query_id'], parent), {}), attempt, calls)
            unique.setdefault(parent, item)
            if status != 'ok':
                continue
            if search:
                check(attempt['score_calls'] > 0, 'search prediction without a charged call')
                vector(attempt.get('prediction'), self.n)
                if parent in scored:
                    check(scored[parent].attempt['prediction'] == attempt['prediction'],
                          'inconsistent prediction for repeated parent')
            scored.setdefault(parent, item)
            if rank is not None:
                ranked[rank] = item
        check(set(ranked) == set(range(1, min(k, len(scored)) + 1)), 'incomplete or excessive Top-K ranks')
        top = [ranked[r] for r in sorted(ranked)]
        check(len({x.parent for x in top}) == len(top), 'duplicate parent in Top-K')
        result.audit.update(attempts=n, valid=valid, failures=dict(failures), unique=len(unique),
                            scored_unique=len(scored), selected=len(top), score_calls=calls)
        if not valid:
            result.note('no_valid_candidates')
        if len(top) < k:
            result.note('incomplete_top_k')
        result.ratio('top_k_fill', len(top), k)
        result.ratio('validity', valid, n)
        result.ratio('invalid_rate', n - valid, n)
        result.ratio('uniqueness', len(unique), valid)
        result.ratio('duplicate_rate', valid - len(unique), valid)
        result.ratio('novelty', len(unique.keys() - self.training.keys()), len(unique))
        result.ratio('valid_unique_yield', len(unique), n)
        scaffolds = scaffold_set(unique.values())
        result.ratio('novel_scaffold_fraction', len(scaffolds - self.seen_scaffolds), len(scaffolds))
        result.ratio('scaffold_coverage', sum(x.structure['scaffold_id'] is not None
                                             for x in unique.values()), len(unique))
        fps = [x.structure['fingerprint'] for x in unique.values()]
        result.values.update(unique_parents=len(unique), unique_scaffolds=len(scaffolds),
                             novel_scaffolds=len(scaffolds - self.seen_scaffolds),
                             selected_scaffolds=len(scaffold_set(top)),
                             selected_novel_scaffolds=len(scaffold_set(top) - self.seen_scaffolds),
                             internal_diversity=internal_diversity(fps), score_calls=calls)
        if 'reference_fingerprint' in q:
            sims = [tanimoto(fp, q['reference_fingerprint']) for fp in fps]
            result.values['best_reference_tanimoto'] = max(sims, default=None)
        if self.reference is not None:
            features = [self.chemnet[key] for key in unique if key in self.chemnet]
            result.ratio('chemnet_coverage', len(features), len(unique))
            result.values['query_fcd'] = (frechet_distance(self.reference, features)
                                          if len(features) == len(unique) else None)
            if result.values['query_fcd'] is None:
                result.note('insufficient_or_missing_chemnet_features')
        return top, list(scored.values())

    def measured(self, q, top, result):
        """Evaluate exactly the preselected assay panel; incomplete panels are not zero hits."""
        budget = self.p['assay_top_k']
        items = [x for x in top[:budget] if 'measured' in x.assessment]
        hits = [x for x in items if self.measured_hit(q, x.assessment['measured'])]
        result.ratio('measured_coverage', len(items), budget)
        result.ratio('observed_subset_hit_rate', len(hits), len(items))
        result.audit.update(measured=len(items), measured_hits=len(hits),
                            measured_hits_without_scaffold=sum(x.structure['scaffold_id'] is None
                                                               for x in hits))
        complete = len(items) == budget
        result.values['measured_hit_scaffolds'] = len(scaffold_set(hits)) if complete else None
        result.values['measured_hit_rate'] = len(hits) / budget if complete else None
        if not complete:
            result.note('incomplete_independent_measurements')
