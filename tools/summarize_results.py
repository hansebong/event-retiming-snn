"""Recompute summaries from saved CSVs. Uses the Python standard library."""
from pathlib import Path
import csv
import hashlib
import json
import math
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_preserved_files():
    source = json.loads((ROOT / 'provenance/source_files.json').read_text())
    records = json.loads((ROOT / 'provenance/result_files.json').read_text())
    for entry in source['files'] + source['notebook_script_extraction'] + records:
        p = ROOT / entry['repository_path']
        if hashlib.sha256(p.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Source hash differs: ' + str(p.relative_to(ROOT)))
    return len(source['files']), len(source['notebook_script_extraction']), len(records)


def ncaltech_summary():
    base = ROOT / 'results/raw/ncaltech101'
    summary = []
    for model, filename in [
        ('ResNet-18', 'resnet18_selector_samples.csv'),
        ('SimpleNet', 'simplenet_selector_samples.csv'),
        ('VGG-SNN', 'vgg_selector_samples.csv'),
        ('VGG-SNN PlanHeads', 'vgg_plan_heads_samples.csv'),
    ]:
        rows = read_csv(base / filename)
        groups = {}
        for row in rows:
            ratio = float(row['spikes_adv']) / float(row['spikes_clean'])
            if not math.isclose(ratio, float(row['spike_ratio']), rel_tol=1e-6):
                raise ValueError('Spike ratio differs in ' + filename)
            if row['variant'] in ('selector', 'baseline', 'fallback'):
                groups.setdefault((row['variant'], float(row['rho'])), []).append(row)
        for (variant, rho), group in sorted(groups.items()):
            assert len(group) == 61 and len({r['idx'] for r in group}) == 61
            assert all(float(r['victim_backward']) == 0 for r in group)
            summary.append({
                'dataset': 'N-Caltech101', 'model': model, 'variant': variant,
                'T': 10, 'rho': rho, 'n': len(group),
                'spike_increase_percent': 100 * (mean(float(r['spike_ratio']) for r in group) - 1),
                'clean_accuracy': mean(float(r['clean_ok']) for r in group),
                'attack_accuracy': mean(float(r['adv_ok']) for r in group),
                'actual_net_movement_ratio': mean(float(r['rho_eff']) for r in group),
                'mean_victim_forwards': mean(float(r['victim_forwards_total']) for r in group),
                'victim_backward': 0, 'source': 'raw/ncaltech101/' + filename,
            })
    splits = []
    for name, evaluation in [('resnet18_training.json', 'resnet18_evaluation.json'),
                             ('simplenet_training.json', 'simplenet_evaluation.json'),
                             ('vgg_training.json', 'vgg_evaluation.json')]:
        d = json.loads((base / name).read_text(encoding='utf-8-sig'))
        e = json.loads((base / evaluation).read_text(encoding='utf-8-sig'))
        split = tuple(frozenset(values) for values in [d['train'], d['validation'], e['recordings']])
        assert list(map(len, split)) == [24, 16, 61]
        a, b, c = split
        assert not (a & b or b & c or a & c) and len(a | b | c) == 101
        splits.append(split)
    assert splits[0] == splits[1] == splits[2]
    return summary, splits


def static_summary():
    out = []
    for path in sorted((ROOT / 'results/raw/static_cifar10').glob('*_epsilon*_timestep.csv')):
        rows = read_csv(path)
        clean = sum(float(r['clean_spikes']) for r in rows)
        adv = sum(float(r['adv_spikes']) for r in rows)
        assert clean > 0 and len({r['timestep'] for r in rows}) == 100
        model = 'ResNet20' if 'resnet20' in path.name else 'VGG5'
        epsilon = int(path.stem.split('_epsilon')[1].split('_')[0])
        out.append({'dataset': 'CIFAR-10', 'model': model, 'T': 100,
                    'epsilon_over_255': epsilon, 'clean_spikes': clean, 'attack_spikes': adv,
                    'spike_increase_percent': 100 * (adv / clean - 1),
                    'attack_identity': 'requires_original_run_configuration',
                    'source': 'raw/static_cifar10/' + path.name})
    assert len(out) == 8
    return out


def main():
    verified = verify_preserved_files()
    ncal, splits = ncaltech_summary()
    static = static_summary()
    write_csv(ROOT / 'results/recomputed/ncaltech101_summary.csv', ncal)
    write_csv(ROOT / 'results/recomputed/static_cifar10_counts.csv', static)
    report = {'source_entries_verified': verified[0],
              'extracted_notebook_scripts_verified': verified[1],
              'raw_result_files_verified': verified[2],
              'ncaltech_summary_rows': len(ncal), 'static_summary_rows': len(static),
              'checks': ['SHA-256 preservation', 'N-Caltech101 per-sample spike ratios',
                         '61 unique sample indices per group', 'selector split 24/16/61 and zero intersections',
                         'same selector split for three models', 'selector victim backward = 0',
                         '100 static timesteps per file'],
              'validation_scope': 'saved files and arithmetic; model execution requires experiment runtime'}
    (ROOT / 'provenance/verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
