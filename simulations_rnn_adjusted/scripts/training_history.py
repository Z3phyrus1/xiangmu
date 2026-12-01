"""Persist epoch metrics and draw comparable training/validation curves."""

import csv
import os
from pathlib import Path
from textwrap import fill


def save_training_history(history, results_dir, figures_dir, prefix, title,
                          plot=True, suffix=''):
    """Save real epoch rows; missing historical metrics remain absent.

    With plot=False only the CSV is saved, so training can checkpoint its
    history every epoch without repeatedly rendering figures.
    """
    if not history:
        raise ValueError('Cannot save an empty training history')
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f'{prefix}_training_history{suffix}.csv'
    columns = list(dict.fromkeys(key for row in history for key in row))
    temporary = csv_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, csv_path)

    figure_path = None
    if plot:
        # Direct Agg canvas works on Windows and on headless training servers.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator, PercentFormatter

        tasks = [task for task in (1, 2) if any(
            row.get(f'{split}_acc{task}') is not None
            for row in history for split in ('train', 'val')
        )]
        fig = Figure(figsize=(5 * (1 + len(tasks)), 4.8), layout='constrained')
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 1 + len(tasks), squeeze=False)[0]
        epochs = [row['epoch'] for row in history]
        styles = [('train', 'Training', '#2767a0', '-'),
                  ('val', 'Validation', '#c87522', '--')]
        for split, label, color, style in styles:
            axes[0].plot(epochs, [row[f'{split}_loss'] for row in history],
                         label=label, color=color, linestyle=style, linewidth=1.8)
        from_log = any(row.get('source') for row in history)
        loss_label = 'Mean loss (logged)' if from_log else 'Mean loss per sample'
        axes[0].set(title='Loss', ylabel=loss_label, ylim=(0, None))
        for ax, task in zip(axes[1:], tasks):
            for split, label, color, style in styles:
                key = f'{split}_acc{task}'
                points = [(row['epoch'], row[key]) for row in history
                          if row.get(key) is not None]
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, label=label, color=color,
                            linestyle=style, linewidth=1.8)
            task_title = f'Task {task} accuracy' + (' (memory)' if task == 2 else '')
            ax.set(title=task_title, ylabel='Accuracy', ylim=(0, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        checkpoints = [row['epoch'] for row in history
                       if row.get('is_best_checkpoint') is True]
        for ax in axes:
            if checkpoints:
                ax.axvline(checkpoints[-1], color='#666666', linestyle=':',
                           linewidth=1.2, label=f'Saved epoch {checkpoints[-1]}')
            ax.set_xlabel('Epoch')
            ax.set_xlim((epochs[0] - .5, epochs[-1] + .5))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis='y', color='#dddddd', linewidth=.6)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(fontsize=9, loc='best')
        fig.suptitle(fill(title, width=40 * len(axes)), fontsize=13)
        if from_log:
            note = 'Recovered from logs: loss 4 d.p.'
            if tasks:
                note += '; accuracy 3 d.p.'
            fig.supxlabel(note,
                          fontsize=9, color='#555555')
        figures_dir.mkdir(parents=True, exist_ok=True)
        figure_path = figures_dir / f'{prefix}_training_curves{suffix}.png'
        fig.savefig(figure_path, dpi=180)
        fig.clear()
    return csv_path, figure_path
