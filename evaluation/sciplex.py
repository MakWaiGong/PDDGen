"""Evaluator-only side of archived sci-Plex development views."""
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


def scoring_inputs(views, task):
    rec = views.manifest['tasks'][task]
    source = views.directory / task
    protocol = load(source / 'protocol.json')
    truth = load(source / 'private/truth.json')
    check(digest(protocol) == rec['protocol_sha256'] and digest(truth) == rec['truth_sha256'] and
          protocol['task'] == task and protocol['status'] == 'development', 'wrong evaluation inputs')
    return protocol, truth
