"""Local-first Python API. Only an explicit download can install a Hub release."""
from .assets import Runs, Weights, verify_history as _verify_history
from .catalog import Data, Experiments, Methods, Tasks
from .paths import Paths


class Lab:
    def __init__(self, root=None):
        self.paths = Paths(root)
        self.data = Data(self.paths)
        self.methods = Methods(self.paths)
        self.tasks = Tasks(self.paths)
        self.experiments = Experiments(self.paths)
        self.weights = Weights(self.paths)
        self.runs = Runs(self.paths)

    def verify_history(self):
        return _verify_history(self.paths)


_default = Lab()
paths, data, methods, tasks = _default.paths, _default.data, _default.methods, _default.tasks
experiments, weights, runs = _default.experiments, _default.weights, _default.runs
verify_history = _default.verify_history
__all__ = ['Lab', 'paths', 'data', 'methods', 'tasks', 'experiments', 'weights', 'runs', 'verify_history']
