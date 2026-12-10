"""Plot saved summary values with an editable data source for each figure."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10,
                         'axes.edgecolor': 'black', 'axes.linewidth': .8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    out = ROOT / 'results/plots'
    out.mkdir(exist_ok=True)
    datasets = [
        ('lif_resnet18_t16', ROOT / 'results/reported/lif_resnet18_t16.csv', 'dataset', None),
        ('ncaltech101_t10', ROOT / 'results/recomputed/ncaltech101_summary.csv', 'model', 'selector'),
    ]
    for name, path, field, variant in datasets:
        rows = read(path)
        if variant:
            rows = [r for r in rows if r['variant'] == variant]
        fig, ax = plt.subplots(figsize=(4.1, 3.0))
        for label, color, marker in zip(sorted({r[field] for r in rows}), ['#0000FF', '#FF9900', '#228B22'], ['o', 's', '^']):
            selected = sorted((r for r in rows if r[field] == label), key=lambda r: float(r['rho']))
            ax.plot([float(r['rho']) for r in selected],
                    [float(r['spike_increase_percent']) for r in selected],
                    color=color, marker=marker, markersize=3.5, linewidth=1.1, label=label)
        ax.set_xlabel(r'Retiming budget $\rho$')
        ax.set_ylabel('Spike increase (%)')
        ax.set_xticks([.1, .2, .3])
        ax.grid(color='.82', linewidth=.6)
        ax.legend(frameon=True, edgecolor='black', fontsize=8)
        fig.tight_layout()
        fig.savefig(out / (name + '.pdf'))
        fig.savefig(out / (name + '.png'), dpi=180)
        plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
