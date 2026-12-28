"""Read-only M5 vs Ridge replay. No deserialization of model artifacts."""
from data_pipeline.sciplex import DevelopmentViews
from pddgen.data.artifacts import file_hash
from pddgen.evaluation import evaluate
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check
from pddgen.lab.paths import inside, verified
from .sciplex import scoring_inputs


def replay_r3(lab):
    experiment = lab.experiments.preview('r3-benchmark')
    spec = load(lab.paths.resolve(experiment['replay']))
    task, run = spec['task'], spec['run']
    check(spec['experiment'] == 'r3-benchmark' and spec['status'] == 'development' and
          task == 'phenotype_retrieval' and run in experiment['runs'] and spec['arm'] == 'M5' and
          spec['reference'] == 'ridge' and spec['reference_run'] == 'sciplex_v2', 'wrong replay protocol')
    receipt = lab.runs.verify(run)
    check(receipt['scope'] == 'receipt_plan_predictions', 'unsealed experiment')
    directory = lab.paths.resolve('runs/' + run)
    path = f"{task}/{spec['arm']}.json"
    lock = load(inside(directory, 'locked.json'))
    predictions = load(verified(inside(directory, path), lock['files'][path]))
    views = DevelopmentViews(lab.paths.root())
    reference = views.ridge(task)
    protocol, truth = scoring_inputs(views, task)
    report, rows = evaluate(protocol, truth, predictions, reference=reference,
                            expected_input_sha256=spec['input_sha256'])
    check(report['primary_metric'] == lab.tasks.describe(task)['primary'], 'unexpected primary metric')
    check(file_hash(inside(directory, 'locked.json')) == lab.runs.describe(run)['sha256'],
          'prediction lock changed during evaluation')
    scores = inside(directory, 'scores/' + path[:-5])
    return report, rows, scores, spec['receipt_sha256']
