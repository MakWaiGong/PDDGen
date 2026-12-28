"""The four v2 development protocols, independent of model choice or training."""
from pddgen.evaluation.validation import check, digest

TASKS = ('perturbation_prediction', 'phenotype_retrieval', 'conditional_generation', 'population_search')


def protocol(config, task, width):
    check(task in TASKS and config['status'] == 'development', 'requires a known development task')
    infer = config['inference']
    rule = dict(task=task, status='development', protocol_version=config['version'], split_id=config['version'],
                split_kind='unseen_scaffold', group_by='scaffold_id', seeds=infer['seeds'],
                minimum_coverage=infer['minimum_coverage'])
    if task == 'perturbation_prediction':
        rule.update(representation='paired_expression')
    elif task == 'phenotype_retrieval':
        rule.update(unique_top_k=infer['retrieval_top_k'], score_direction='higher', retrieval_mode='discovery')
    else:
        rule.update(unique_top_k=infer['top_k'], attempts_per_query=infer['attempts'],
                    scoring_calls_per_query=infer['calls'], chemistry='rdkit', chemistry_version=config['rdkit'])
        if task == 'conditional_generation':
            rule.update(calibrated=False, evaluator_sha256=digest('no calibrated evaluator'))
        else:
            rule.update(assay_top_k=infer['assay_top_k'], weights=[1 / width] * width,
                        scales=[1] * width, tolerances=[None] * width, epsilon=infer['epsilon_rmse'])
    return rule
