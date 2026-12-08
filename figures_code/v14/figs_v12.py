#!/usr/bin/env python3
"""Manuscript figures v12 (corrected H01/H02 aggregates; derived from figs_v3.py: axis limits, shared Fig. 3 scale).
   Earlier note: Manuscript figures v3 (single-column F1, F2, F5, F6; colour F3; F4 unchanged in content).
Reads only the frozen aggregate tables of the PREP-D-R3 input (data/...). No re-estimation."""
import csv, math, sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.text import Text

I = Path(sys.argv[1]); O = Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5, 'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'axes.unicode_minus': True, 'mathtext.fontset': 'dejavusans', 'savefig.dpi': 600})
COL = 3.5; TWO = 7.16
C = ['#0B5CAD', '#B64040', '#0F766E']; M = ['o', 's', '^']; LS = ['-', '--', '-.']
GRAY = '#6B7280'; TXT = '#172033'
FROZEN = 'T04_HF6/endpoints_primary.csv'; GRID = 'T04_HF6/grid_81.csv'; T1 = 'T05/T1_cohorts_windows.csv'
S8 = 'T05_HF2/S8_EXPLORATORY_POST_G3.csv'; S9 = 'T05_HF2/S9_EXPLORATORY_POST_G3.csv'
B1 = 'X04/B_contrasts.csv'; BS = 'X04/B_sensitivity.csv'; WA = 'X04/availability_summary.csv'
CACHE = {}; QA = []

def rows(f, **kw):
    if f not in CACHE:
        with (I / 'data' / f).open(newline='', encoding='utf-8-sig') as h:
            CACHE[f] = list(csv.DictReader(h))
    return [r for r in CACHE[f] if all(r.get(k) == str(w) for k, w in kw.items())]

def one(f, **kw):
    r = rows(f, **kw); assert len(r) == 1, (f, kw, len(r)); return r[0]

def num(x):
    try:
        z = float(x); return z if math.isfinite(z) else None
    except (TypeError, ValueError):
        return None

def panel(ax, text, x=0.0):
    ax.text(x, 1.04, text, transform=ax.transAxes, ha='left', va='bottom', fontweight='bold', fontsize=8)

def vgrid(ax):
    ax.set_axisbelow(True); ax.grid(axis='x', color='#D7DEE8', lw=.5)

def zero(ax): ax.axvline(0, color='.35', lw=.7, zorder=1)

def err(ax, r, y, cols=('value', 'ci_low', 'ci_high'), idx=0, ms=4.2):
    z, l, h = (num(r[c]) for c in cols); assert None not in (z, l, h) and l <= h
    ax.plot([l, h], [y, y], color=C[idx], lw=1.2, solid_capstyle='butt', zorder=3)
    for e in (l, h): ax.plot([e, e], [y - .09, y + .09], color=C[idx], lw=.8, zorder=3)
    ax.plot(z, y, marker=M[idx], mfc=C[idx], mec='white', mew=.5, ms=ms, ls='none', zorder=4)

def ylabels(ax, labels):
    ax.set_yticks(range(len(labels)), labels); ax.set_ylim(len(labels) - .5, -.5)
    ax.tick_params(axis='y', length=0)

def save(fig, name):
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); W, H = fig.canvas.get_width_height(); bad = []; small = 99
    hidden = set()
    for a in fig.axes:
        for axis, lim in [(a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())]:
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not min(lim) - 1e-9 <= tk.get_loc() <= max(lim) + 1e-9: hidden.update((id(tk.label1), id(tk.label2)))
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden: continue
        b = t.get_window_extent(rend)
        if b.width == 0: continue
        small = min(small, t.get_fontsize())
        if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1: bad.append(t.get_text())
    assert not bad, (name, bad)
    fig.savefig(O / f'{name}.pdf'); fig.savefig(O / f'{name}.png', dpi=600)
    QA.append((name, round(fig.get_figwidth(), 2), round(fig.get_figheight(), 2), small)); plt.close(fig)

ARM = {'S': 'DaLiA (source)', 'T_E4': 'GalaxyPPG E4', 'T_GW5': 'GalaxyPPG GW5'}
DELTA = {'delta_cohort': r'$\Delta_{\mathrm{cohort}}$', 'delta_device': r'$\Delta_{\mathrm{device}}$', 'delta_total': r'$\Delta_{\mathrm{total}}$'}

# ---------------- Fig. 1: study design, vertical, one column ----------------
nd = one(T1, dataset='DaLiA', device='S')['subjects']; ng = one(T1, dataset='GalaxyPPG', device='T_E4')['subjects']
nw = one(WA, arm='WELCH', cohort='T_WESAD', delta_e4_s=0, sensitivity='MAIN')['n_subjects']
fig = plt.figure(figsize=(COL, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
EDGE = '#4d596a'
def box(x, y, w, h, head, body='', face='#f5f7f9', edge=EDGE, lw=.9, hy=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=.012', edgecolor=edge, facecolor=face, lw=lw))
    ax.text(x + w / 2, y + h - (hy or .028), head, ha='center', va='top', fontsize=8, fontweight='bold', color=TXT)
    if body: ax.text(x + w / 2, y + h - (hy or .028) - .062, body, ha='center', va='top', fontsize=7.5, linespacing=1.15, color=TXT)
def arrow(a, b, ls='-', color='#414b59', cs='arc3'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=.9, color=color, linestyle=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))
# top row: source and frozen model
box(.03, .755, .45, .225, f'DaLiA (source), n = {nd}', 'Empatica E4\nRespiBAN chest ECG')
box(.56, .755, .41, .225, 'Frozen on DaLiA', 'Model and threshold $\\tau$\n(nested LOSO)', face='#e9f0f8')
arrow((.485, .868), (.555, .868)); ax.text(.52, .89, 'fit', ha='center', va='bottom', fontsize=7.5)
# GalaxyPPG container with paired devices
box(.03, .285, .94, .375, f'GalaxyPPG, n = {ng}', face='#fbfcfd', hy=.022)
ax.text(.5, .305, 'Same participants, time and activities; Polar H10 ECG', ha='center', va='bottom', fontsize=7.5, color=TXT)
box(.065, .39, .37, .165, 'GalaxyPPG E4', 'Empatica E4', face='white')
box(.565, .39, .37, .165, 'GalaxyPPG GW5', 'Galaxy Watch 5', face='white')
arrow((.44, .472), (.56, .472)); ax.text(.50, .495, r'$\Delta_{\mathrm{device}}$', ha='center', va='bottom', fontsize=8)
# cohort contrast: DaLiA E4 -> GalaxyPPG E4 (solid); frozen transfer (dashed)
arrow((.25, .75), (.25, .56)); ax.text(.235, .605, r'$\Delta_{\mathrm{cohort}}$', ha='right', va='center', fontsize=8,
                                       bbox=dict(facecolor='#fbfcfd', edgecolor='none', pad=.6))
arrow((.765, .75), (.765, .56), ls=(0, (3, 2)))
ax.text(.78, .605, 'applied\nunchanged', ha='left', va='center', fontsize=7, color='#414b59', linespacing=1.05,
        bbox=dict(facecolor='#fbfcfd', edgecolor='none', pad=.4))
# WESAD exploratory
box(.03, .085, .94, .155, f'WESAD, n = {nw} (exploratory)', 'Empatica E4, RespiBAN ECG; stationary windows only', face='#f7f7f7', edge='#8a94a3')
ax.text(.5, .022, r'$\Delta_{\mathrm{total}}$ = GW5 $-$ DaLiA.  Solid: contrasts; dashed: frozen transfer', ha='center', va='bottom', fontsize=7, color=TXT)
save(fig, 'fig1_design')

# ---------------- Fig. 2: confirmatory decomposition, one column ----------------
fig, axs = plt.subplots(4, 1, figsize=(COL, 4.35), gridspec_kw=dict(hspace=.95))
fig.subplots_adjust(left=.31, right=.965, top=.915, bottom=.075)
spec = [('E1', 'level', '(a) Coverage at frozen threshold', 'Coverage (%)', (0, 100)),
        ('E1', 'contrast', '(b) Coverage contrasts', 'Contrast (pp)', (-14, 20)),
        ('E2', 'level', '(c) P90 error at 80% coverage', 'P90 absolute HR error (bpm)', (0, 70)),
        ('E2', 'contrast', '(d) Error contrasts', 'Contrast (bpm)', (-60, 26))]
for ax, (ep, kind, title, xl, lim) in zip(axs, spec):
    qs = ['S', 'T_E4', 'T_GW5'] if kind == 'level' else ['delta_cohort', 'delta_device', 'delta_total']
    for j, q in enumerate(qs): err(ax, one(FROZEN, endpoint=ep, quantity=q), j, idx=j)
    ylabels(ax, [ARM[q] for q in qs] if kind == 'level' else [DELTA[q] for q in qs])
    if kind == 'contrast':
        zero(ax); th = 10 if ep == 'E1' else 2
        for t in (-th, th): ax.axvline(t, color='.45', ls=(0, (3, 2)), lw=.75, zorder=1)
    ax.set_xlim(*lim); ax.set_xlabel(xl, labelpad=1.5); vgrid(ax); panel(ax, title, x=-.42)
fig.legend(handles=[Line2D([0], [0], color='.3', marker='o', ms=3.5, lw=1.1, label='Point and 95% CI'),
                    Line2D([0], [0], color='.45', ls=(0, (3, 2)), lw=.75, label='Practical bound (10 pp; 2 bpm)')],
           loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, handlelength=1.8, columnspacing=1.0)
save(fig, 'fig2_decomposition')

# ---------------- Fig. 3: timing grid, colour, two columns ----------------
CM = {'E1': LinearSegmentedColormap.from_list('cov', ['#f7fbff', '#9ecae1', '#2171b5', '#08306b']),
      'E2': LinearSegmentedColormap.from_list('err', ['#fff7ec', '#fdbb84', '#e34a33', '#7f0000'])}
fig, axs = plt.subplots(2, 2, figsize=(TWO, 5.4))
fig.subplots_adjust(left=.07, right=.975, bottom=.085, top=.95, wspace=.2, hspace=.5)
for j, ep in enumerate(['E1', 'E2']):
    for k, q in enumerate(['delta_cohort', 'delta_device']):
        ax = axs[j, k]; rr = rows(GRID, arm='WELCH', method='COMBINED', endpoint=ep, quantity=q); assert len(rr) == 81
        a = np.zeros((9, 9)); sig = np.zeros((9, 9), bool)
        for r in rr:
            x = int(float(r['delta_gw5_s'])); y = int(float(r['delta_e4_s']))
            a[y + 4, x + 4] = float(r['value']); lo, hi = float(r['ci_low']), float(r['ci_high']); sig[y + 4, x + 4] = lo > 0 or hi < 0
        low, high = a.min(), a.max()
        # darker = larger magnitude of the contrast
        mag = np.abs(a); cm = CM[ep]
        top = max(abs(float(r['value'])) for qq in ('delta_cohort', 'delta_device') for r in rows(GRID, arm='WELCH', method='COMBINED', endpoint=ep, quantity=qq))
        norm = Normalize(0, top)
        ax.pcolormesh(np.arange(-4.5, 5, 1), np.arange(-4.5, 5, 1), mag, cmap=cm, norm=norm, shading='flat', edgecolors='white', linewidth=.4)
        for iy in range(9):
            for ix in range(9):
                rgba = cm(norm(mag[iy, ix])); lum = rgba[0] * .299 + rgba[1] * .587 + rgba[2] * .114
                col = 'white' if lum < .5 else '#111111'
                ax.text(ix - 4, iy - 4 + .14, f'{a[iy, ix]:.1f}'.replace('-', '−'), ha='center', va='center', fontsize=7, color=col)
                if sig[iy, ix]: ax.plot(ix - 4, iy - 4 - .26, marker='o', mfc='none', mec=col, mew=.65, ms=2.9, ls='none')
        ax.set(xticks=range(-4, 5), yticks=range(-4, 5), xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
        ax.set_xlabel('GW5 timing shift (s)', labelpad=1); ax.set_ylabel('E4 timing shift (s)', labelpad=1)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.tick_params(length=2, pad=1.5)
        unit = 'pp' if ep == 'E1' else 'bpm'
        panel(ax, f"({chr(97 + j * 2 + k)}) {'Coverage' if ep == 'E1' else 'P90 error'}: " + DELTA[q] + f' ({unit});  range {low:.2f} to {high:.2f}'.replace('-', '−'))
fig.text(.5, .012, 'Color: magnitude, on one scale per row (darker = larger). Circle: 95% CI excludes zero.', ha='center', fontsize=7.5)
save(fig, 'fig3_timing_grid')

# ---------------- Fig. 4: risk-coverage, one column (unchanged content) ----------------
fig, ax = plt.subplots(figsize=(COL, 2.55)); fig.subplots_adjust(left=.14, right=.97, bottom=.17, top=.80)
for i, (name, f, kw) in enumerate([('S', 'T03/risk_coverage_source.csv', dict(scope='ALL', method='COMBINED')),
                                   ('T_E4', 'T04/risk_coverage_galaxy.csv', dict(device='T_E4', arm='WELCH', method='COMBINED')),
                                   ('T_GW5', 'T04/risk_coverage_galaxy.csv', dict(device='T_GW5', arm='WELCH', method='COMBINED'))]):
    rr = sorted(rows(f, **kw), key=lambda r: float(r['target_coverage'])); assert len(rr) == 41
    xx = [num(r['actual_coverage']) * 100 if num(r['actual_coverage']) is not None else np.nan for r in rr]
    yy = [num(r['p90_bpm']) if num(r['p90_bpm']) is not None else np.nan for r in rr]
    ax.plot(xx, yy, color=C[i], ls=LS[i], marker=M[i], markevery=5, ms=3, lw=1.2, label=ARM[name])
    for r, x, y in zip(rr, xx, yy):
        if abs(float(r['target_coverage']) - .8) < 1e-10 and not np.isnan(y): ax.plot(x, y, marker=M[i], color=C[i], ms=5.5, mec='white', mew=.6, ls='none', zorder=5)
ax.axvline(80, color='.45', ls=':', lw=.8); ax.set(xlim=(59, 101), ylim=(0, None), xlabel='Retained coverage (%)', ylabel='P90 absolute HR error (bpm)')
ax.set_xticks([60, 70, 80, 90, 100]); ax.set_axisbelow(True); ax.grid(color='#D7DEE8', lw=.5)
fig.legend(loc='upper center', bbox_to_anchor=(.55, 1.0), ncol=2, handlelength=2.4, columnspacing=1.0)
save(fig, 'fig4_risk_coverage')

# ---------------- Fig. 5: activity mix and ECG reference, one column ----------------
WC = [Line2D([0], [0], marker=M[i], color=C[i], ls='-', lw=1.1, ms=3.8, label=n) for i, n in enumerate(['Welch', 'CNN'])]
fig, axs = plt.subplots(4, 1, figsize=(COL, 5.1), gridspec_kw=dict(hspace=.85, height_ratios=[4, 4, 3.4, 3.4]))
fig.subplots_adjust(left=.36, right=.965, top=.925, bottom=.065)
LEV = ['All activities', 'Shared activities', 'Shared, reweighted', 'All minus reweighted']
for ax, ep, title, xl in [(axs[0], 'E1', '(a) Cohort step, coverage', r'$\Delta_{\mathrm{cohort}}$ coverage (pp)'),
                          (axs[1], 'E2', '(b) Cohort step, P90 error', r'$\Delta_{\mathrm{cohort}}$ P90 error (bpm)')]:
    for ai, arm in enumerate(['WELCH', 'CNN']):
        off = (-.17, .17)[ai]
        for j, lev in enumerate(['L0', 'L1', 'L2', 'L0-L2']):
            r = (one(S8, source_table='X1_levels', sensitivity='MAIN', arm=arm, level=lev, endpoint=ep, quantity='delta_cohort') if j < 3
                 else one(S8, source_table='X1_cohort_contrasts', sensitivity='MAIN', arm=arm, endpoint=ep, contrast='L0_minus_L2_delta_cohort'))
            err(ax, r, j + off, idx=ai, ms=3.8)
        r = one(S8, source_table='X1_81point_ranges', sensitivity='MAIN', arm=arm, level='L2', endpoint=ep, quantity='delta_cohort')
        ax.plot([float(r['min_over_81']), float(r['max_over_81'])], [2 + (-.36, .36)[ai]] * 2, color='#AAB4C3', lw=2.0, solid_capstyle='butt', zorder=2)
    ylabels(ax, LEV); zero(ax); vgrid(ax); ax.set_xlabel(xl, labelpad=1.5); ax.margins(x=.08); panel(ax, title, x=-.55)
for ax, ep, title, xl in [(axs[2], 'E1', '(c) Stationary windows, coverage', 'Coverage contrast (pp)'),
                          (axs[3], 'E2', '(d) Stationary windows, P90 error', 'P90 error contrast (bpm)')]:
    for ai, arm in enumerate(['WELCH', 'CNN']):
        for j, (f, con, sens) in enumerate([(B1, 'B1', 'MAIN'), (BS, 'B1', 'STEADY'), (B1, 'B2', 'MAIN')]):
            err(ax, one(f, arm=arm, endpoint=ep, contrast=con, delta_e4_s=0, sensitivity=sens), j + (-.15, .15)[ai], ('point', 'ci_low', 'ci_high'), ai, ms=3.8)
    ylabels(ax, ['WESAD $-$ DaLiA', 'same, steady state', 'GalaxyPPG E4\n$-$ WESAD']); zero(ax); vgrid(ax)
    ax.set_xlabel(xl, labelpad=1.5); ax.margins(x=.08); panel(ax, title, x=-.55)
fig.legend(handles=WC + [Line2D([0], [0], color='#AAB4C3', lw=2.0, label='81-point range')], loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=3, handlelength=1.6, columnspacing=1.0)
save(fig, 'fig5_activity_reference')

# ---------------- Fig. 6: ranking and calibration, one column ----------------
fig, axs = plt.subplots(3, 1, figsize=(COL, 3.35), gridspec_kw=dict(hspace=.95, height_ratios=[3, 2, 3]))
fig.subplots_adjust(left=.30, right=.965, top=.89, bottom=.095)
ax = axs[0]
for i, d in enumerate(['S', 'T_E4', 'T_GW5']):
    for ai, arm in enumerate(['WELCH', 'CNN']):
        err(ax, one(S9, source_table='X2_discrimination', dataset=d, arm=arm), i + (-.15, .15)[ai], ('auroc', 'auroc_ci_low', 'auroc_ci_high'), ai, ms=3.8)
ylabels(ax, [ARM[d] for d in ['S', 'T_E4', 'T_GW5']]); ax.set_xlim(.5, 1.0); ax.set_xlabel('AUROC (error > 5 bpm)', labelpad=1.5); vgrid(ax); panel(ax, '(a) Discrimination', x=-.43)
ax = axs[1]
for i, arm in enumerate(['WELCH', 'CNN']):
    err(ax, one(S9, source_table='X2_delta_device_paired', arm=arm), i, ('delta_device_auroc', 'ci_low', 'ci_high'), i, ms=3.8)
ylabels(ax, ['Welch', 'CNN']); zero(ax); vgrid(ax); ax.set_xlim(-.13, .02); ax.set_xticks([-.1, -.05, 0]); ax.set_xlabel(r'Paired $\Delta$AUROC, GW5 $-$ E4', labelpad=1.5); panel(ax, '(b) Device difference', x=-.43)
ax = axs[2]
for i, d in enumerate(['S', 'T_E4', 'T_GW5']):
    for ai, arm in enumerate(['WELCH', 'CNN']):
        z = float(one(S9, source_table='X2_calibration', dataset=d, arm=arm)['slope'])
        ax.plot(z, i + (-.15, .15)[ai], marker=M[ai], mfc=C[ai], mec='white', mew=.5, ms=4.2, ls='none', zorder=4)
ylabels(ax, [ARM[d] for d in ['S', 'T_E4', 'T_GW5']]); ax.set_xlim(0, 1.8); ax.set_xticks([0, .5, 1, 1.5]); ax.axvline(1, color='.45', ls=':', lw=.8)
ax.set_xlabel('Calibration slope (1 = calibrated)', labelpad=1.5); vgrid(ax); panel(ax, '(c) Calibration', x=-.43)
fig.legend(handles=WC, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, handlelength=1.6)
save(fig, 'fig6_ranking_calibration')

for q in QA: print('RENDERED', *q)
