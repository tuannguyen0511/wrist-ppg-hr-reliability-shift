"""Graphical abstract: observed and motion-predicted coverage at one frozen threshold. Reads locked aggregate tables only."""
import sys, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
root, out = sys.argv[1], sys.argv[2]
a = pd.read_csv(root+'/outputs/H06_L2/l2_forecast.csv'); b = pd.read_csv(root+'/outputs/H07_N/N1/n1_forecast.csv')
print(a.columns.tolist()); print(b.columns.tolist())
def pick(d, **k):
    for c, v in k.items(): d = d[d[c] == v]
    assert len(d) == 1, (k, len(d)); return d.iloc[0]
def fo(r):
    f = [c for c in r.index if c.lower() in ('forecast','forecast_e1','predicted_e1','e1_forecast')][0]
    o = [c for c in r.index if c.lower() in ('observed_e1','e1_observed','observed')][0]
    return float(r[f]), float(r[o])
rows = [(n,)+fo(pick(a, target=t, arm='WELCH', score='COMBINED', K=5)) for n, t in (('Same sensor, new people\n(GalaxyPPG E4)','T_E4'),('Same sensor, new people\n(WESAD E4)','WESAD'),('New people and sensor\n(Galaxy Watch 5)','T_GW5'))]
rows.append(('New people, sensor, setting\n(WildPPG, blind)',)+fo(pick(b, population='ALL', polarity='PRIMARY', arm='WELCH', score='COMBINED', K=5)))
print(rows)
plt.rcParams.update({'font.family':'Arial','font.size':6.5,'pdf.fonttype':42,'axes.linewidth':.6})
fig, ax = plt.subplots(figsize=(3, 1.72)); fig.subplots_adjust(left=.425, right=.97, top=.86, bottom=.185)
for i, (n, f, o) in enumerate(rows):
    ax.plot([o, f], [i, i], color='.65', lw=1.2, zorder=1)
    ax.plot(f, i, 'o', mfc='white', mec='#B64040', mew=1.1, ms=5, zorder=3, label='Predicted from wrist motion' if i == 0 else None)
    ax.plot(o, i, 'o', color='#0B5CAD', ms=5, zorder=2, label='Observed' if i == 0 else None)
    ax.text(102.2, i-.30, f'{f-o:+.1f} pp', ha='right', va='center', fontsize=6.5)
ax.axvline(80.1, color='.4', ls=':', lw=.8); ax.text(79.6, 3.42, 'source', ha='right', va='center', fontsize=6, color='.35')
ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(3.6, -.65); ax.set_xlim(68, 102.5)
ax.set_xlabel('Windows kept at one frozen threshold (%)', labelpad=1.5); ax.tick_params(length=2, pad=2)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.legend(loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.02), handletextpad=.2, columnspacing=1)
fig.savefig(out+'/graphical_abstract.pdf'); fig.savefig(out+'/graphical_abstract.png', dpi=600)
