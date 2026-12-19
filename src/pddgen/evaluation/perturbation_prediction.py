"""Evaluate predicted endpoints, paired changes, and plate-specific signal."""
from collections import defaultdict

from .metrics import Score, agreement, centroid, cosine, mse, pearson, spearman, subtract
from .validation import check, fields, text, vector


class PerturbationPrediction:
    def __init__(self, p, truth, queries):
        self.mode = p['representation']
        self.n = len(truth['panel'])
        self.primary = 'embedding_mse' if self.mode == 'embedding' else 'delta_pcc'
        self.observed = {}
        self.plates = defaultdict(list)
        self.goals = defaultdict(list)
        for qid, q in queries.items():
            y = vector(q.get('observed'), self.n)
            text(q.get('parent_id'))
            if self.mode == 'paired_expression':
                y = subtract(y, vector(q.get('baseline'), self.n))
            else:
                check('baseline' not in q, 'baseline only allowed with paired_expression')
            self.observed[qid] = y
            if 'plate_id' in q and self.mode != 'embedding':
                self.plates[q['context_id'], text(q['plate_id'])].append(qid)
            if 'goal' in q:
                goal = tuple(vector(q['goal'], self.n))
                self.goals[q['context_id'], goal].append(qid)
        centers = defaultdict(list)
        for row in truth['training']:
            if 'delta' in row:
                key = text(row.get('context_id')), text(row.get('plate_id'))
                centers[key].append(vector(row['delta'], self.n))
        self.centers = {k: centroid(v) for k, v in centers.items()}

    def response(self, q, row):
        y = vector(row['response'], self.n)
        return subtract(y, q['baseline']) if self.mode == 'paired_expression' else y

    def score(self, q, row):
        fields(row, 'query_id seed status response', 'elapsed_ms')
        y = self.observed[q['query_id']]
        pred = self.response(q, row)
        if self.mode == 'embedding':
            return Score({'embedding_mse': mse(y, pred), 'embedding_cosine': cosine(y, pred)})
        result = Score({'delta_pcc': pearson(y, pred), 'delta_mse': mse(y, pred),
                        'delta_cosine': cosine(y, pred), 'plate_centered_pcc': None,
                        'within_plate_pcc': None})
        result.ratio('direction_agreement', *agreement(y, pred))
        if result.values['delta_pcc'] is None:
            result.note('constant_delta')
        if self.mode == 'paired_expression':
            result.values.update(state_pcc=pearson(q['observed'], row['response']),
                                 state_mse=mse(q['observed'], row['response']))
        center = self.centers.get((q['context_id'], q.get('plate_id')))
        if center is not None:
            result.values['plate_centered_pcc'] = pearson(subtract(y, center), subtract(pred, center))
        else:
            result.note('no_training_plate_center')
        if 'plate_id' not in q:
            result.note('no_test_plate')
        return result

    def finish(self, p, queries, rows, units):
        # Keep the test panel fixed: do not improve a plate score by dropping a hard drug.
        for seed in p['seeds']:
            for qids in self.plates.values():
                by_parent = defaultdict(list)
                for qid in qids:
                    by_parent[queries[qid]['parent_id']].append(qid)
                if len(by_parent) < 2 or not self._complete(rows, qids, seed):
                    for qid in qids:
                        units[qid, seed].note('insufficient_or_incomplete_plate')
                    continue
                actual, predicted = {}, {}
                for parent, ids in by_parent.items():
                    actual[parent] = centroid([self.observed[i] for i in ids])
                    predicted[parent] = centroid([self.response(queries[i], rows[i, seed]) for i in ids])
                a, b = centroid(actual.values()), centroid(predicted.values())
                for parent, ids in by_parent.items():
                    r = pearson(subtract(actual[parent], a), subtract(predicted[parent], b))
                    for i in ids:
                        units[i, seed].values['within_plate_pcc'] = r
                        if r is None:
                            units[i, seed].note('constant_plate_residual')
            for (_, goal), qids in self.goals.items():
                if self._complete(rows, qids, seed):
                    actual = [mse(self.observed[i], goal) for i in qids]
                    predicted = [mse(self.response(queries[i], rows[i, seed]), goal) for i in qids]
                    correlation = spearman(actual, predicted)
                    for i in qids:
                        units[i, seed].values['goal_distance_spearman'] = correlation
                else:
                    for i in qids:
                        units[i, seed].values['goal_distance_spearman'] = None
                        units[i, seed].note('incomplete_goal_panel')

    @staticmethod
    def _complete(rows, qids, seed):
        return all(rows.get((qid, seed), {}).get('status') == 'ok' for qid in qids)
