"""Plot verified development seeds and sample SD; no inferred confidence intervals."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True,
                        help='Byte-identical summary from a verified return')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    if data['schema'] != 'round3-seed-replication-summary-v1':
        raise ValueError('Unexpected summary schema')
    args.out.mkdir(parents=True, exist_ok=True)
    styles = {42: ('o', -.05), 0: ('s', 0), 1: ('^', .05)}
    colors = ['#21618C', '#BA4A00']
    for mode, title in [('selection_bf16', 'BF16, matching training validation'),
                        ('inference_fp32', 'FP32 inference')]:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout='constrained')
        for ax, metric, view in zip(axes, ['macro_f1', 'en_macro_f1', 'kk_macro_f1'],
                                    ['Pooled development', 'English development', 'Silver Kazakh development']):
            for x, (dataset, color) in enumerate(zip(['base', 'en_plus'], colors)):
                group = data['groups'][dataset][mode][metric]
                if group['n'] != 3:
                    raise ValueError('Figure requires all three seeds')
                ax.errorbar(x, group['mean'], yerr=group['sample_sd'],
                            fmt='_', markersize=20, linewidth=2, capsize=8,
                            color=color, label='Mean ± sample SD' if x == 0 else None)
                for run in data['runs']:
                    if run['dataset'] == dataset:
                        marker, offset = styles[run['seed']]
                        ax.scatter(x + offset, run[mode][metric], marker=marker,
                                   s=35, color=color,
                                   label=f"Seed {run['seed']}" if x == 0 else None, zorder=3)
            ax.set(title=view, ylabel='Three-class macro-F1',
                   xticks=[0, 1], xticklabels=['Base', 'Base + 651 EN'], xlim=(-.4, 1.4))
            ax.grid(axis='y', alpha=.2)
        axes[0].legend(fontsize=7, loc='lower left')
        fig.suptitle(f'{title}: seeds 42, 0, 1; 1,000 updates each', fontsize=11)
        fig.supxlabel('Selected development split; descriptive seed variation, not held-out evidence or a confidence interval', fontsize=9)
        for suffix in ['png', 'pdf']:
            fig.savefig(args.out / f'seed_comparison_{mode}.{suffix}', dpi=180)
        plt.close(fig)
    print('Saved separate BF16 and FP32 seed figures:', args.out)


if __name__ == '__main__':
    main()
