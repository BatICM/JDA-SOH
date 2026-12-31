"""独立绘图。python plot_results.py --help 查看可选实验。"""
import argparse
from configs import mit_main as cfg, mit_cv, selfdata as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

def read_predictions(group):
    path = cfg.RESULTS / group / f'seed_{cfg.RANDOM_SEED}' / f'target_predictions_{group}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'请先运行 MIT_main.py，缺少预测文件 {path}')
    data = pd.read_csv(path).sort_values('cycle')
    if data.empty or data.battery.nunique() != 1 or data.cycle.duplicated().any():
        raise ValueError(f'每组需包含一块目标电池，且循环编号唯一。请检查 {path}')
    data = data.loc[np.isfinite(data.true_SOH) & (data.true_SOH > 0)]
    if data.empty or not np.isfinite(data[['cycle', 'predicted_SOH']].to_numpy()).all():
        raise ValueError(f'缺少有效的 SOH 标签、预测或循环编号。请检查 {path}')
    return data


def error_histogram(ax, error, compact=False):
    # D 组若出现中段突降，避免直方图遮挡实际 SOH。
    inset = ax.inset_axes([.12, .19, .29 if compact else .42, .34])
    # 以零为分界，每个区间宽 0.5 个百分点，按有效循环总数归一化。
    limit = max(5, np.ceil(np.abs(error).max()))
    edges = np.arange(-limit, limit + .5, .5)
    pct = np.histogram(error, bins=edges)[0] * 100 / len(error)
    left = edges[:-1]
    inset.bar(left, pct, width=.48, align='edge',
              color=np.where(left < 0, cfg.NEGATIVE, cfg.POSITIVE))
    inset.axvline(0, color='#64748b', ls='--', lw=.6)
    inset.set(xlim=(-limit, limit), ylim=(0, max(52, pct.max() * 1.08)))
    inset.xaxis.set_major_locator(MultipleLocator(2 * np.ceil(limit / 6)))
    inset.yaxis.set_major_locator(MultipleLocator(25))
    inset.tick_params(labelsize=9, length=2, pad=1)
    inset.set_xlabel('SOH error (%)', fontsize=10, labelpad=0)
    inset.set_ylabel('Cycles (%)', fontsize=10, labelpad=1)
    for spine in inset.spines.values():
        spine.set_linewidth(.6)


def draw_panel(ax, group, data):
    x = data.cycle.to_numpy()
    true, pred = 100 * data[['true_SOH', 'predicted_SOH']].to_numpy().T
    error = pred - true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    for mask, color in [(error < 0, cfg.NEGATIVE), (error >= 0, cfg.POSITIVE)]:
        ax.fill_between(x, true, pred, where=mask, interpolate=True,
                        color=color, alpha=.53, linewidth=0)
    ax.plot(x, pred, color=cfg.PRED_COLOR, lw=.9, marker='o', markevery=7,
            markersize=2, markerfacecolor='white', markeredgewidth=.45)
    ax.plot(x, true, color=cfg.TRUE_COLOR, lw=1.1)
    ax.set_xlim(0, x.max() * 1.012)
    ax.set_ylim(min(74.7, min(pred.min(), true.min()) - .5),
                max(100.3, max(pred.max(), true.max()) + .5))
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1eaf3', lw=.55)
    for side in ('right', 'top'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('Original cycle number', fontsize=13, labelpad=2)
    ax.set_ylabel('SOH (%)', fontsize=13, labelpad=3)
    ax.text(0, 1.04, f'({group.lower()})', transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='bottom')
    title = (f'Group {group} · ') + data.battery.iloc[0]
    label = (f'{title}\n'
             f'MAE {mae:.3f}%\nRMSE {rmse:.3f}%')
    ax.text(1, 1, label, transform=ax.transAxes, va='top', ha='right',
            fontsize=cfg.FONT_SIZE, linespacing=.88)
    middle = (x > x.max() * .41) & (x < x.max() * .55)
    compact = np.any(np.minimum(true, pred)[middle] < 89)
    error_histogram(ax, error, compact)



def mit_main():
    panels = {g: read_predictions(g) for g in cfg.GROUPS}
    fig, axes = plt.subplots(2, 2, figsize=cfg.FIGSIZE)
    fig.subplots_adjust(left=.078, right=.983, bottom=.10, top=.936, wspace=.29, hspace=.50)
    for ax, (group, data) in zip(axes.flat, panels.items()):
        draw_panel(ax, group, data)
    return fig


def mit_validation():
    table = pd.read_csv(mit_cv.RESULTS / 'summary.csv')
    labels = ['Overall' if b == 'all' else f'Batch {b[1:]}' for b in table.batch]
    x = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, unit, title in zip(axes, ['fold', 'battery'], ['Policy average', 'Battery average']):
        for name, offset, color in [('MAE', -.19, '#285a88'), ('RMSE', .19, '#38a6a6')]:
            values = table[f'{unit}_macro_{name}_percentage_points']
            ax.bar(x + offset, values, width=.36, color=color, label=name)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e1eaf3')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('SOH error (pp)')
    axes[1].legend(loc='lower center', bbox_to_anchor=(.5, -.26), ncol=2, frameon=False)
    return fig


def self_validation():
    folder = sc.RESULTS / 'Selfdata_CV' / f'seed_{sc.RANDOM_SEED}'
    scores = pd.read_csv(folder / 'per_battery.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 5), sharey=True, constrained_layout=True)
    b.axvline(0, ls='--', lw=.8, color='#64748b')
    for i, row in scores.iterrows():
        color = ['#515ba3', '#d8849e', '#461874'][int(row.group)-1]
        tag = sc.output_tag(row.source.split('+'), [row.battery])
        data = pd.read_csv(folder / row.battery / f'target_predictions_{tag}.csv')
        valid = (data.true_SOH > 0) & np.isfinite(data.true_SOH)
        error = 100 * (data.predicted_SOH[valid] - data.true_SOH[valid])
        mae, rmse = row.MAE_percentage_points, row.RMSE_percentage_points
        a.plot([mae, rmse], [i, i], color=color, lw=1)
        a.plot(mae, i, 'o', color=color, mfc='white', label='MAE' if i == 0 else None)
        a.plot(rmse, i, 'D', color=color, ms=5, label='RMSE' if i == 0 else None)
        b.boxplot(error, positions=[i], vert=False, widths=.55, manage_ticks=False,
                  patch_artist=True, boxprops=dict(facecolor=color, alpha=.5),
                  medianprops=dict(color='black'), flierprops=dict(markersize=2))
        if i and scores.group.iloc[i-1] != row.group:
            for ax in (a, b):
                ax.axhline(i-.5, color='#c9d3df', lw=.8)
    a.set_yticks(range(len(scores)), scores.battery)
    a.set_ylim(len(scores)-.4, -.6)
    a.set_xlim(0, max(.1, scores.RMSE_percentage_points.max() * 1.09))
    a.set_xlabel('Error metric (pp)')
    b.set_xlabel('Predicted SOH − measured SOH (pp)')
    a.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    return fig


PLOTS = {'MIT_main': mit_main, 'MIT_CV': mit_validation,
         'Selfdata_CV': self_validation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=PLOTS, nargs='?', default='MIT_main')
    key = parser.parse_args().experiment
    with plt.rc_context({'font.family': 'serif', 'font.size': cfg.FONT_SIZE,
                         'font.serif': [cfg.FONT, 'DejaVu Serif']}):
        try:
            fig = PLOTS[key]()
        except FileNotFoundError as exc:
            parser.error(f'请先运行 {key}.py，缺少 {exc.filename or exc}')
        output = cfg.ROOT / 'figures' / f'{key}.png'
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=cfg.DPI, facecolor='white', bbox_inches='tight')
        plt.close(fig)
        print(output)


if __name__ == '__main__':
    main()
