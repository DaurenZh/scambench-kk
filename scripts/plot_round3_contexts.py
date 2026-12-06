"""Plot verified single-seed context comparisons; development only, matching BF16."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', type=Path,
                        default=ROOT / 'data/experiments/round3_2026-11-30')
    args = parser.parse_args()
    role = json.loads((args.experiments / 'role_context_verified/verification.json').read_text())
    long = json.loads((args.experiments / 'long_context_verified/verification.json').read_text())
    if role['baseline']['bf16'] != long['baseline']['bf16']:
        raise ValueError('Context comparisons require the identical verified baseline')
    rows = [role['baseline']['bf16'], role['context']['bf16'], long['context']['bf16']]
    labels = ['Contents 256', 'Speaker tags 256', 'Contents 512']
    colors = ['#21618C', '#B76B16', '#A93226']
    out = args.experiments / 'long_context_verified/figures'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    width = .23
    for index, (row, label, color) in enumerate(zip(rows, labels, colors)):
        x = np.arange(3) + (index - 1) * width
        values = [row[key] for key in ['macro_f1', 'en_macro_f1', 'kk_macro_f1']]
        axes[0].plot(x, values, 'o', color=color, label=label, markersize=7)
        for where, value in zip(x, values):
            axes[0].annotate(f'{value:.4f}', (where, value), xytext=(0, 7),
                             textcoords='offset points', ha='center', fontsize=7)
        axes[1].bar(np.arange(2) + (index - 1) * width,
                    [row['attack_misses'], row['legitimate_false_alarms']],
                    width, color=color, label=label)
    axes[0].set(xticks=np.arange(3), xticklabels=['Pooled', 'English', 'Silver Kazakh'],
                ylabel='Three-class macro-F1', ylim=(.86, .94), title='Risk classification')
    axes[1].set(xticks=np.arange(2), xticklabels=['Attack misses', 'False alarms'],
                ylabel='Conversations', title='Pooled binary errors')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Context screens: seed 42, 1,000 updates, matching BF16 development inference', fontsize=11)
    fig.supxlabel('Reused development set; one fitted seed per format; no independent evaluation or uncertainty estimate', fontsize=9)
    for extension in ['png', 'pdf']:
        fig.savefig(out / ('context_comparison_bf16.' + extension), dpi=180)
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
