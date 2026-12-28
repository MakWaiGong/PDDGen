"""M5 adapter for the two public R4 tasks; never opens evaluator inputs."""
import torch

from pddgen.evaluation.validation import check
from pddgen.models.search import distance
from pddgen.training.predict import visible_inputs


def query_tensors(model, queries, device):
    # Only these two tasks are admitted. No prior or search controller is needed.
    x = torch.tensor([q['baseline'] for q in queries], device=device, dtype=torch.float32)
    dt = x.new_tensor([[q['dose_nm'], q['time_h']] for q in queries])
    context = model.context(x, dt)
    if 'target' not in queries[0]:
        return x, context
    return context, x.new_tensor([q['target'] for q in queries])


@torch.no_grad()
def public_predictions(model, plan, entry, task, public, device, code):
    meta = dict(config=plan['old_config'], params={'genes': model.head.genes},
                training_corpus_sha256=plan['config']['fold_sha256']['train'],
                panel_sha256=plan['config']['fold_sha256']['panel'], environment=plan['env'])
    lookup, visible = visible_inputs(public, meta)
    protocol = public['protocol']
    check(protocol['task'] == task and protocol['status'] == 'development' and
          protocol['seeds'] == [entry['seed']], 'not the paired development protocol')
    queries = list(lookup.values())
    rows = [dict(query_id=q, seed=entry['seed'], status='ok') for q in lookup]
    if task == 'perturbation_prediction':
        x, context = query_tensors(model, queries, device)
        pred = x + model.response(context, model.encode_parents([q['smiles'] for q in queries]))
        for row, response in zip(rows, pred.tolist(), strict=True):
            row['response'] = response
    else:
        check(task == 'phenotype_retrieval' and protocol['retrieval_mode'] == 'discovery' and
              protocol['score_direction'] == 'higher' and protocol['unique_top_k'] == 5,
              'unexpected retrieval rule')
        context, targets = query_tensors(model, queries, device)
        for i, (query, row) in enumerate(zip(queries, rows, strict=True)):
            library = query['library']
            pred = model.response(context[i:i+1], model.encode_parents(library))
            scores = -distance(pred, targets[i], protocol)[0]
            row['scores'] = dict(zip(library, scores.tolist(), strict=True))
    arm = entry['variant']
    return dict(task=task, run_id=f'{task}-r4-{arm}', method=f'PDDGen/M5-R4-{arm}',
                visible_fields=visible, model_sha256=entry['model'], code_sha256=code,
                pretraining='none external', rows=rows, **public['bindings'])
