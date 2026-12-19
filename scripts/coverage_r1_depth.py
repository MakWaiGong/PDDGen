"""Offline R1 island/lineage replay. Stdlib only; no model, assay, or project imports.

python -B -I -S scripts/coverage_r1_depth.py           # exclusive publication
python -B -I -S scripts/coverage_r1_depth.py --check   # read-only comparison
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
GEN = 'runs/response_sciplex_r1/generation/'
MANIFEST = 'reports/PDDGen_Response_Function_R1_manifest.json'
REPORT = ROOT / 'reports/PDDGen_Coverage_R1_depth.json'
LOCK = '3a37c17d20d8017a81e05dcff7fa0c2b73f0e17ee0131da33023fe2e66da0a36'
CODE = ('training/response_generation.py', 'models/response_prior.py', 'models/grammar.py',
        'models/search.py', 'evaluation/chemistry.py')
SEEDS, GROUPS = (29, 31), (1, 4, 16)
ARMS = [['M5raw', 0], ['M6', 0], ['M7', 0], ['M7_swap', 0]] + [[f'M8_{p}', p] for p in GROUPS]
WIDTH, ROUNDS, K, N = 32, 4, 5, 45


def require(test, why):
    if not test:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                          allow_nan=False).encode())


def inputs():
    raw = (ROOT / MANIFEST).read_bytes()
    manifest = json.loads(raw)
    files = manifest['artifacts']
    fingerprints = {MANIFEST: sha(raw)}

    def checked(name, expected):
        path = GEN + name
        data = (ROOT / path).read_bytes()
        fingerprints[path] = sha(data)
        require(fingerprints[path] == expected == files[path], 'hash mismatch: ' + path)
        return data

    lock = json.loads(checked('locked.json', LOCK))
    plan = json.loads(checked('plan.json', lock['plan']))
    require(manifest['primary_locks'] == [plan['base'], LOCK] and
            plan['base'] == files['runs/response_sciplex_r1/locked.json'], 'base binding')
    code = {rel: sha((ROOT / 'src/pddgen' / rel).read_bytes()) for rel in CODE}
    require(digest(code) == plan['code'], 'generation code changed')
    for rel, value in code.items():
        path = 'src/pddgen/' + rel
        require(manifest['sources_and_reports'].get(path, value) == value, 'manifest: ' + path)
        fingerprints[path] = value
    cfg = plan['cfg']
    require((cfg['initial'], cfg['round_size'], cfg['attempts'], cfg['top_k'], plan['n'],
             cfg['seeds'], cfg['islands'], plan['arms']) ==
            (WIDTH, WIDTH, WIDTH * ROUNDS, K, N, list(SEEDS), list(GROUPS), ARMS), 'R1 design')
    names = {f'{arm}_{s}.jsonl' for arm, _ in ARMS for s in SEEDS}
    require(set(lock['logs']) == names and len(names) * N * WIDTH * ROUNDS == plan['budget'], 'log set')
    results = {arm: [] for arm, p in ARMS if p}
    for arm, p in ARMS:
        for seed in SEEDS:
            name = f'{arm}_{seed}.jsonl'
            log = lock['logs'][name]
            rows = [json.loads(line) for line in checked(name, log['sha256']).splitlines()]
            require(len(rows) == N and all((r['arm'], r['seed'], r['query'], len(r['attempts']),
                    len(r['rounds'])) == (arm, seed, q, WIDTH * ROUNDS, ROUNDS)
                    for q, r in enumerate(rows)), name + ': rows/order')
            start = digest([[item['raw'] for item in r['attempts'][:WIDTH]] for r in rows])
            require(start == log['initial'] and (not p or start == lock['logs'][f'M7_{seed}.jsonl']['initial']),
                    name + ': initial pool')
            if p:
                for r in rows:
                    try:
                        results[arm].append(replay(r, p))
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{name}: query {r['query']}: {exc}") from exc
    runs = sum(len(rows) for rows in results.values())
    return dict(sha256=fingerprints, generation_code=plan['code'], script_sha256=sha(Path(__file__).read_bytes()),
                checked_logs=len(names), checked_log_attempts=plan['budget'], replayed_trajectories=runs,
                replayed_rounds=runs * ROUNDS, replayed_attempts=runs * ROUNDS * WIDTH,
                matched_M7_initial_by_seed={s: lock['logs'][f'M7_{s}.jsonl']['initial'] for s in SEEDS}), results


def rank(items, archive):
    # All R1 Elite.hit values are False. Only the first of each nonempty scaffold has priority.
    ordered = sorted(archive, key=lambda i: (items[i]['rmse'], i))
    first = {}
    for i in ordered:
        if items[i]['scaffold']:
            first.setdefault(items[i]['scaffold'], i)
    preferred = set(first.values())
    return list(first.values()) + [i for i in ordered if i not in preferred]


def migrate(items, local, ordered):
    after, used, holes = local[:], set(), []
    for j, i in enumerate(local):
        tag = items[i]['scaffold'] if i is not None else None
        if tag and tag not in used:
            used.add(tag)
        else:
            holes.append(j)
    # Do not clear an incumbent if there is no eligible donor among the first P.
    donors = (i for i in ordered[:len(local)] if items[i]['scaffold'] and items[i]['scaffold'] not in used)
    for j, i in zip(holes, donors):
        after[j] = i
        used.add(items[i]['scaffold'])
    return after


def replay(row, p, width=WIDTH):
    items = row['attempts']
    seen, nodes, rounds = set(), {}, []
    leaders = [None] * p
    for r, expected in enumerate(row['rounds']):
        before, local = leaders, leaders[:]
        new, writes, counts = [0] * p, [], Counter()
        for i in range(r * width, (r + 1) * width):
            item, j = items[i], (i % width) % p
            status, parent = item['status'], item.get('parent')
            counts[status] += 1
            require(status in ('ok', 'duplicate', 'length', 'empty', 'syntax', 'chemistry') and
                    (status == 'ok') == ('rmse' in item) and
                    (status in ('ok', 'duplicate', 'length')) == (parent is not None), f'status {i}')
            if parent is not None:
                require((parent in seen) == (status == 'duplicate'), f'deduplication {i}')
                seen.add(parent)  # The original trial marks even overlength parents as seen.
            if status != 'ok':
                continue
            require(math.isfinite(item['rmse']) and item['rmse'] >= 0, f'score {i}')
            src = before[j]  # Never use a better candidate from this same batch.
            depth = 0 if src is None else nodes[src][1] + 1
            streak = nodes[src][2] + 1 if src is not None and src // width == r - 1 else 0
            require(0 <= streak <= depth <= r, f'ancestry {i}')
            nodes[i] = (src, depth, streak)
            new[j] += 1
            if local[j] is None or item['rmse'] < items[local[j]]['rmse']:
                local[j] = i
                writes.append(i)
        ordered = rank(items, nodes)
        leaders = migrate(items, local, ordered)
        actual = dict(end=(r + 1) * width, scored=len(nodes), active=sum(x > 0 for x in new),
                      effective=sum(new)**2 / sum(x*x for x in new) if any(new) else None,
                      distinct_scaffolds=len({items[i]['scaffold'] for i in nodes if items[i]['scaffold']}),
                      leader_count=sum(i is not None for i in leaders))
        require(actual == expected, f'round {r}: {actual} != {expected}')
        rounds.append(dict(before=before, local=local, after=leaders, writes=writes, new=new,
                           status=dict(counts), effective=actual['effective']))
    top = ordered[:K]
    require({i: t['rank'] for i, t in enumerate(items) if 'rank' in t} ==
            {i: n for n, i in enumerate(top, 1)}, 'final rank mismatch')
    return dict(seed=row['seed'], query=row['query'], rounds=rounds,
                ok=[[i, *node] for i, node in nodes.items()], top=top)


def distribution(values):
    data = [v for v in values if v is not None]
    return dict(n=len(data), missing=len(values) - len(data), mean=fmean(data) if data else None,
                hist=dict(sorted(Counter(data).items())))


def summarize(traces, p):
    totals = [Counter() for _ in range(ROUNDS)]
    eff = [[] for _ in totals]
    slots, queries, depths, streaks = (defaultdict(list) for _ in range(4))
    for t in traces:
        nodes = {i: (src, depth, streak) for i, src, depth, streak in t['ok']}
        by_group = [Counter() for _ in range(p)]
        by_run = Counter()
        for r, step in enumerate(t['rounds']):
            eff[r].append(step['effective'])
            run = Counter()
            for j, (a, b, c, n) in enumerate(zip(step['before'], step['local'], step['after'], step['new'])):
                led, occupied = a is not None, c is not None
                fresh = led and a // WIDTH == r - 1
                prev = t['rounds'][r - 1]['before'][j] if r else None
                reused = r < ROUNDS - 1
                changed = led and a != c
                flags = dict(feedback=led, fallback=r > 0 and not led, active=n > 0, post_active=r > 0 and n > 0,
                             productive=led and n > 0, fallback_active=r > 0 and not led and n > 0,
                             fresh=fresh, fresh_productive=fresh and n > 0,
                             fresh_mutant=fresh and nodes[a][1] > 0, older=led and not fresh,
                             prior_update_used=led and a != prev,
                             prior_replacement_used=led and prev is not None and a != prev,
                             local_improved=led and a != b, migration=b != c,
                             migration_fill=b is None and occupied, migration_swap=b is not None and b != c,
                             filled=not led and occupied, replaced=changed, occupied=occupied,
                             replaced_used=changed and reused, filled_used=not led and occupied and reused,
                             own_child_used=changed and reused and c == b)
                by_group[j].update(flags)
                by_group[j].update(feedback_ok=n if led else 0, fallback_ok=n if r and not led else 0)
                run.update(flags)
                run.update(slot_rounds=1, attempts=WIDTH // p, new_ok=n,
                           feedback_ok=n if led else 0, fallback_ok=n if r and not led else 0,
                           fresh_ok=n if fresh else 0, feedback_attempts=WIDTH // p if led else 0)
                if led:
                    depths['used_leader'].append(nodes[a][1])
                if not reused:
                    depths['final_leader'].append(nodes[c][1] if occupied else None)
            for label in ('feedback', 'productive', 'fresh', 'fresh_mutant', 'fresh_productive',
                          'replaced_used', 'prior_update_used', 'prior_replacement_used'):
                by_run[label] += int(run[label] > 0)
            run['local_writes'] = len(step['writes'])
            run.update({'status_' + k: v for k, v in step['status'].items()})
            totals[r].update(run)
        for key, count in by_run.items():
            queries[key].append(count)
        for j, group in enumerate(by_group):
            for key, value in group.items():
                slots[key].append(value)
            require(group['feedback'] + group['fallback'] == ROUNDS - 1 and
                    group['fresh'] + group['older'] == group['feedback'] and
                    group['productive'] + group['fallback_active'] == group['post_active'] and
                    group['replaced_used'] == group['prior_replacement_used'] and
                    group['replaced_used'] + group['filled_used'] == group['prior_update_used'], 'feedback accounting')
            slots['new_ok'].append(sum(s['new'][j] for s in t['rounds']))
            slots['max_depth'].append(max((nodes[i][1] for i in nodes if i % p == j), default=None))
            slots['max_streak'].append(max((nodes[i][2] for i in nodes if i % p == j), default=None))
            for key, steps in (('max_leader_depth', t['rounds']), ('max_used_depth', t['rounds'][:-1])):
                slots[key].append(max((nodes[s['after'][j]][1] for s in steps if s['after'][j] is not None),
                                      default=None))
        for name, field in (('trajectory_max_leader', 'after'), ('trajectory_max_used', 'before')):
            depths[name].append(max((nodes[i][1] for s in t['rounds'] for i in s[field] if i is not None), default=None))
        for metric, axis in ((depths, 1), (streaks, 2)):
            metric['ok'].extend(v[axis] for v in nodes.values())
            metric['trajectory_max'].append(max((v[axis] for v in nodes.values()), default=None))
            metric['top1'].append(nodes[t['top'][0]][axis] if t['top'] else None)
            metric['top5'].extend(nodes[i][axis] for i in t['top'])
            metric['top5'].extend([None] * (K - len(t['top'])))
            metric['top5_max'].append(max((nodes[i][axis] for i in t['top']), default=None))
    feedback = Counter()
    for counts in totals[1:]:
        feedback.update(counts)
    require(feedback['new_ok'] == feedback['feedback_ok'] + feedback['fallback_ok'] and
            feedback['slot_rounds'] == feedback['feedback'] + feedback['fallback'], 'round accounting')
    require(len(depths['ok']) == sum(c['new_ok'] for c in totals) == sum(slots['new_ok']) and
            len(depths['used_leader']) == feedback['feedback'] and
            sum(slots['feedback_ok']) == feedback['feedback_ok'] and
            sum(slots['fallback_ok']) == feedback['fallback_ok'], 'candidate accounting')

    def hist(mapping):
        return {k: distribution(v) for k, v in mapping.items()}

    def effective(values):
        nonempty = [v for v in values if v is not None]
        return dict(nonempty=len(nonempty), empty=len(values)-len(nonempty),
                    mean_nonempty=fmean(nonempty) if nonempty else None, mean_zero_filled=sum(nonempty)/len(values))
    return dict(trajectories=len(traces), island_trajectories=p * len(traces), attempts_per_island_round=WIDTH // p,
                rounds=[dict(**c, effective=effective(v)) for c, v in zip(totals, eff)],
                after_initial=dict(**feedback, effective=effective(sum(eff[1:], []))),
                per_island=hist(slots), rounds_per_trajectory_any_island=hist(queries),
                depth=hist(depths), consecutive_round_edges=hist(streaks))


def self_test():
    # Tied scores, same-batch improvements, migration across islands, cross-island
    # duplicate, no improvement in round 2, and a birth-round gap on the last edge.
    items = [dict(status='syntax') for _ in range(16)]
    for i, tag, score in [(0,'A',6), (1,'A',9), (2,'B',7), (4,'C',5), (6,'D',4),
                          (10,'E',4), (11,'B',8), (12,'F',3)]:
        items[i] = dict(status='ok', parent=str(i), scaffold=tag, rmse=score)
    items[5] = dict(status='duplicate', parent='4')
    for k, i in enumerate([12, 6, 10, 4, 0], 1):
        items[i]['rank'] = k
    rounds = [dict(end=4*(r+1), scored=n, active=a, effective=e, distinct_scaffolds=s, leader_count=2)
              for r, (n, a, e, s) in enumerate([(3,2,9/5,2), (5,1,1,4), (7,2,2,5), (8,1,1,6)])]
    t = replay(dict(seed=0, query=0, attempts=items, rounds=rounds), 2, 4)
    require(t['rounds'][0]['after'] == [0, 2] and t['rounds'][2]['after'] == [6, 2] and
            [6, 0, 1, 1] in t['ok'] and [11, 2, 1, 0] in t['ok'] and [12, 6, 2, 0] in t['ok'], 'lineage test')
    require(migrate(items, [0, 1, None], [0, 1]) == [0, 1, None], 'unfilled migration test')
    late = [dict(status='length', parent='X'), dict(status='duplicate', parent='X'),
            dict(status='ok', parent='Y', rmse=0.5, scaffold=None, rank=1), dict(status='empty')]
    late_rounds = [dict(end=2, scored=0, active=0, effective=None, distinct_scaffolds=0, leader_count=0),
                   dict(end=4, scored=1, active=1, effective=1, distinct_scaffolds=0, leader_count=1)]
    t = replay(dict(seed=0, query=0, attempts=late, rounds=late_rounds), 2, 2)
    require(t['ok'] == [[2, None, 0, 0]] and t['rounds'][1]['after'] == [2, None], 'fallback test')
    items[5]['status'] = 'ok'
    items[5]['rmse'] = 1
    try:
        replay(dict(seed=0, query=0, attempts=items, rounds=rounds), 2, 4)
    except ValueError as error:
        require('deduplication 5' in str(error), 'wrong rejection reason')
    else:
        raise ValueError('accepted a re-scored duplicate')


NOTES = {
    'scope': 'R1 开发账本，45 查询 × 2 种子，非 90 个独立生物样本。只用账本状态、母体与骨架标识、已记录 RMSE；未重跑生成、标准化、预测或读取响应数据。不能推断药效、搜索空间覆盖率或最优群数。',
    'checks': '生成锁固定；计划和全部 14 份日志同时核对锁和 manifest，核对生成代码组合摘要、轨迹标识、预算和初始 raw 摘要。仅三条 M8 臂逐轨迹复核去重、每轮全部 6 项检查点及最终排名；具体领头身份与谱系为源码推算，不是另有实测标签。',
    'trace': 'traces[arm] 按 seed、query 排列；日志名 {arm}_{seed}.jsonl，行号=query+1。轨迹内尝试 i、群 j、轮 r 均从 0 起，r=i//32，j=(i%32)%P。每轮每群 32/P 次提案共享 before[j]，null 表示独立采样；local 为局部选优后，after 为迁移后，writes 为局部每次写入的 i，new 按群计本轮新增评分。ok 每行 [i, 提案来源领头 i 或 null, 深度, 连续轮边数]；top 按最终排名列 i。',
    'units': 'rounds[0] 为初始化；after_initial 合并第 1–3 轮。每项默认单位是群×轨迹×轮；attempts、*_attempts、new_ok、*_ok、status_*、local_writes 按候选计。per_island 为每个固定群槽×轨迹的次数分布（active、filled、migration、occupied、new_ok 等含初始化）；rounds_per_trajectory_any_island 每轮满足条件的群至少一个就计 1 轮。',
    'feedback': 'feedback=轮前有领头，fallback=初始化后无领头、退回独立提案；active=新增至少 1 个 ok，productive=feedback 且 active。fresh=所用领头生于紧邻上轮，older=使用更早出生领头；fresh_mutant 另要求深度>0，fresh_productive 另要求当轮有 ok。prior_update_used=上轮净填入或更换领头后本轮确实使用，prior_replacement_used 只计更换已有领头；首轮填入不是替换。',
    'updates': 'local_improved 指已有领头严格降 RMSE；migration 为局部选优后由共享档案重新分配，含空位和覆盖，未必跨群。filled、replaced 比较 before 与 after（空转有、已有换人）；*_used 表示确实还有下一轮使用，不计最后一轮。own_child_used 为前有领头、当轮本群新胜者保留至下一轮；同轮多次 writes 不是多次反馈。',
    'depth': '只给轨迹内首次可评分的规范母体编号；重复不重评。无领头则深度 0，否则用轮前领头深度 +1；沿用或迁移不增加代数。consecutive_round_edges 为从该节点往回连续相邻出生轮的边数，遇跨轮间隔即止（若直接父代不是紧邻上轮出生则为 0）。深度是提案依赖，不是化学编辑距离或解码 token。',
    'hist': 'hist 计数，mean 仅非缺失。max_depth、max_streak 按生成归属群取最大，max_leader_depth、max_used_depth 按领头所在群计，后者不含末轮更新。used_leader 是各次实际使用的领头（可重复），final_leader 是末轮迁移后领头；top1、top5 为全轨迹档案按非空骨架优先入选，不等同末轮领头。未填满的 Top-5 名额、无候选的最大值或空领头为 missing，不当深度 0。',
    'effective': '当轮各群新增可评分数 n_j，有效群数=(Σn_j)²/Σn_j²，空轮为 null；同时列排除空轮和空轮按 0 两种均值。它衡量评分产出的均衡性，不是出现过领头的群数。',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    self_test()
    provenance, traces = inputs()
    arms, by_seed = {}, {}
    for arm, records in traces.items():
        p = int(arm.split('_')[1])
        arms[arm] = summary = summarize(records, p)
        by_seed[arm] = {s: summarize([t for t in records if t['seed'] == s], p) for s in SEEDS}
        print(arm, 'per_island_means', {k: round(summary['per_island'][k]['mean'], 5) for k in
              ('feedback', 'productive', 'fresh', 'prior_update_used', 'replaced_used', 'own_child_used')})
        print('depth', {k: summary['depth'][k] for k in ('trajectory_max', 'top1', 'top5')})
        print('rounds (feedback, fallback, productive, new_ok, replaced, replaced_used)',
              [tuple(c[k] for k in ('feedback','fallback','productive','new_ok','replaced','replaced_used'))
               for c in summary['rounds']])
    report = dict(definitions=NOTES, provenance=provenance, arms=arms, by_seed=by_seed, traces=traces)
    payload = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + '\n').encode()
    if args.check:
        require(REPORT.read_bytes() == payload, 'report differs from replay')
    elif not args.dry_run:
        with REPORT.open('xb') as stream:
            stream.write(payload)
        require(REPORT.read_bytes() == payload, 'report readback')
    print('sha256', sha(payload), 'bytes', len(payload))


if __name__ == '__main__':
    main()
