"""Bounded structural experiment on frozen validation prompts, not a functional leaderboard.

Use the original decoder, scorer and ordinary migration without changing the R1/R2
code commitments. A separate process subsequently scores each immutable seed.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path
from time import monotonic

import torch
from rdkit import rdBase

from coverage_search import (ROOT, SETTINGS, State, advance, check, digest, file_hash,
                             load, load_model, runtime, save, update_leaders)

CONFIG = ROOT / 'configs/experiments/search_r3.json'
R2 = ROOT / 'runs/coverage_sciplex_r2'


def validate(cfg):
    b = cfg['large']
    n, width, init, steps = (b[k] for k in ('attempts', 'width', 'initial', 'rounds'))
    check(all(type(t) is int and t > 0 for t in (n, width, init, steps, b['score_ceiling'])) and
          (n, width, init, steps) == (65536, 2048, 16384, 24) and
          n == b['score_ceiling'] == init + steps * width, 'bad R3 budget')
    check(b['checkpoints'] == [16384, 24576, 32768, 49152, 65536] and
          cfg['seeds'] == [3029, 3031] and all(type(s) is int for s in cfg['seeds']), 'bad grid or seeds')
    expected = {'independent': [0, False, 1], 'islands256': [256, True, 1],
                'local256': [256, False, 1], 'short512': [512, False, 8],
                'islands64': [64, True, 1], 'islands128': [128, True, 1]}
    check(digest(cfg['arms']) == digest(expected) and cfg['controls'] ==
          [k for k in expected if k != 'islands256'], 'unregistered comparison')
    for groups, migrate, stride in cfg['arms'].values():
        check(steps % stride == 0 and (not groups or (not init % groups and not width % groups)),
              'uneven proposals')
    limits = cfg['limits']
    check(limits['physical_draws'] == 16 * (init + len(expected) * (n-init)) and
          limits['logical_draws'] == 16 * len(expected) * n and
          0 < limits['max_seconds_per_seed'] <= 9000 and 0 < limits['max_log_bytes_per_seed'] <= 2**30
          and limits['min_free_bytes'] >= 6 * 2**30, 'resource cap drift')
    return b


class Fork(State):
    """Isolate every mutable collection. A stride controls when offspring can become parents."""

    def __init__(self, initial, groups, migrate, stride):
        check(not initial.groups and initial.attempts > 0 and type(groups) is int and groups >= 0 and
              type(migrate) is bool and (groups or not migrate) and type(stride) is int and stride >= 1,
              'bad branch specification')
        super().__init__(initial.query, initial.stream, groups, initial.visited.copy(),
                         initial.archive.copy(), initial.depth.copy(), initial.attempts)
        self.migrate, self.stride, self.rounds = migrate, stride, 0
        self.waiting = []
        self.promote(self.archive)

    def promote(self, fresh):
        if not self.groups:
            return
        if self.migrate:
            super().reselect(fresh)
        else:
            for entry in fresh:
                slot = entry.index % self.groups
                old = self.leaders[slot]
                if old is None or (not entry.hit, entry.loss, entry.index) < (not old.hit, old.loss, old.index):
                    self.leaders[slot] = entry

    def reselect(self, fresh):
        self.rounds += 1
        self.waiting.extend(fresh)
        if self.rounds % self.stride == 0:
            self.promote(self.waiting)
            self.waiting.clear()


def provenance(cfg):
    check(file_hash(R2/'plan.json') == cfg['r2_plan'], 'different reference plan')
    old = load(R2/'plan.json')
    check(file_hash(Path(__file__).with_name('coverage_search.py')) == old['source'] and
          old['cfg'] == load(SETTINGS) and old['cfg']['decoder_batch'] == 1024, 'R2 code or inputs changed')
    return old


def check_limits(out, limits, started, size):
    check(monotonic()-started < limits['max_seconds_per_seed'], 'process time cap; stop')
    check(size <= limits['max_log_bytes_per_seed'] and
          shutil.disk_usage(out).free >= limits['min_free_bytes'], 'disk cap; stop')


@torch.no_grad()
def run(dest, seed, device):
    cfg = load(CONFIG)
    b = validate(cfg)
    check(seed in cfg['seeds'], 'unregistered seed')
    old = provenance(cfg)
    out = dest / str(seed)
    check(not out.exists(), 'fresh seed directory required')
    started = monotonic()
    source = file_hash(__file__)
    env = runtime(device, seed)
    model, params, opts, ids = load_model(old['cfg'], device)
    check(len(ids) == 8 and ids == old['prompt_ids'] and opts['radius'] == old['radius'] and
          opts['temperature'] == old['temperature'], 'unmatched R2 setting')
    out.mkdir(parents=True, exist_ok=False)
    save(out/'plan.json', dict(cfg=cfg, source=source, seed=seed, prompt_ids=ids,
                               env=env, r2_source=old['source'], settings=file_hash(CONFIG)))
    plan = file_hash(out/'plan.json')
    print('plan', seed, plan, flush=True)
    logs = {}
    initial = [State(q, seed, 0) for q in range(8)]

    def stage(name, states, width, rounds):
        start = monotonic()
        path = out/(name+'.jsonl.gz')
        prev_size = sum(a['bytes'] for a in logs.values())
        first = states[0].attempts
        draws = calls = 0
        with path.open('xb') as raw, gzip.open(raw, 'wt', encoding='utf8', compresslevel=1) as log:
            for step in range(rounds):
                check_limits(out, cfg['limits'], started, prev_size+raw.tell())
                offset = first+step*width
                check(all(s.attempts == offset for s in states), 'non-contiguous steps')
                # Arm name deliberately absent: identical base and per-token noise per query/round.
                a, c = advance(model, params, states, width, ['R3', seed, offset], opts,
                               old['cfg']['decoder_batch'], log)
                draws += a
                calls += c
                if (step+1) % 8 == 0:
                    print(seed, name, step+1, draws, calls, round(monotonic()-start, 1), flush=True)
        check(all(s.attempts == first+width*rounds and not getattr(s, 'waiting', []) for s in states)
              and draws == width*rounds*len(states) and 0 <= calls <= draws, 'incomplete stage')
        entry = dict(hash=file_hash(path), bytes=path.stat().st_size, draws=draws, calls=calls,
                     first=first, width=width, rounds=rounds, seconds=monotonic()-start, plan=plan)
        check_limits(out, cfg['limits'], started, prev_size+entry['bytes'])
        logs[name] = entry
        save(out/(name+'.json'), entry)
        print('sealed', seed, name, entry, flush=True)

    with rdBase.BlockLogs():
        stage('initial', initial, b['initial'], 1)
        for name, spec in cfg['arms'].items():
            states = [Fork(state, *spec) for state in initial]
            stage(name, states, b['width'], b['rounds'])
            del states
    check(sum(v['draws'] for v in logs.values()) == cfg['limits']['physical_draws']//2 and
          file_hash(__file__) == source and cfg == load(CONFIG) and file_hash(out/'plan.json') == plan and
          old == provenance(cfg), 'changed plan or incomplete budget')
    save(out/'locked.json', dict(logs=logs, plan=plan, elapsed_seconds=monotonic()-started))
    print('search lock', seed, file_hash(out/'locked.json'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = p.parse_args()
    run(args.out, args.seed, args.device)
