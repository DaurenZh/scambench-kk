"""Static heatmaps of verified development crossover scores, by language and precision."""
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
    parser.add_argument('--analysis', type=Path,
                        default=ROOT / 'data/experiments/round3_2026-11-30/context_crossover_verified')
    args = parser.parse_args()
    data = json.loads((args.analysis / 'verification.json').read_text())
    cells = data['cells']
    fig, axes = plt.subplots(3, 2, figsize=(9, 10), layout='constrained')
    for row, (metric, view) in enumerate([('macro_f1', 'Pooled'), ('en_macro_f1', 'English'),
                                        ('kk_macro_f1', 'Silver Kazakh')]):
        for column, precision in enumerate(['bf16', 'fp32']):
            ax = axes[row, column]
            values = np.array([[cells[f'{model}_eval{cap}_{precision}']['metrics'][metric]
                                for cap in [256, 512]] for model in ['base256', 'long512']])
            picture = ax.imshow(values, cmap='Blues', vmin=.84, vmax=.94)
            ax.set(title=f'{precision.upper()} · {view}', xlabel='Evaluation cap', ylabel='Training cap',
                   xticks=[0, 1], xticklabels=['256', '512'], yticks=[0, 1], yticklabels=['256', '512'])
            for i in range(2):
                for j in range(2):
                    label = f'{values[i, j]:.4f}' + ('\nnative cap' if i == j else '')
                    ax.text(j, i, label, ha='center', va='center', fontsize=12,
                            color='white' if values[i, j] > .9 else '#152536')
    fig.colorbar(picture, ax=axes.ravel().tolist(), label='Three-class macro-F1', shrink=.75)
    fig.suptitle('Development context crossover: two saved checkpoints, zero parameter updates', fontsize=12)
    fig.supxlabel('Seed 42; reused development labels; crossed caps are distribution-shift diagnostics', fontsize=10)
    out = args.analysis / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf']:
        fig.savefig(out / ('crossover_heatmaps.' + extension), dpi=180)
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
