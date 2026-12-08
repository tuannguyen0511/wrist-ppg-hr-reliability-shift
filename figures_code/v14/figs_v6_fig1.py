#!/usr/bin/env python3
"""Figure 1 for manuscript v6 (V07: final model applied to both target arms; source scored out of fold).
Derived from figs_v5_fig1.py. Usage: figs_v6_fig1.py <unused> <outdir>."""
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
nd, ng, nw = 15, 23, 15   # cohort sizes, unchanged from v3
fig = plt.figure(figsize=(COL, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
EDGE = '#4d596a'
def box(x, y, w, h, head, body='', face='#f5f7f9', edge=EDGE, lw=.9, hy=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=.012', edgecolor=edge, facecolor=face, lw=lw))
    ax.text(x + w / 2, y + h - (hy or .028), head, ha='center', va='top', fontsize=8, fontweight='bold', color=TXT)
    if body: ax.text(x + w / 2, y + h - (hy or .028) - .062, body, ha='center', va='top', fontsize=7.5, linespacing=1.15, color=TXT)
def arrow(a, b, ls='-', color='#414b59', cs='arc3'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=.9, color=color, linestyle=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))
# top row: source and frozen model
box(.03, .755, .45, .225, f'DaLiA (source), n = {nd}', 'Empatica E4, chest ECG\nscored out of fold')
box(.56, .755, .41, .225, 'Frozen on DaLiA', 'Final model and\nthreshold $\\tau$', face='#e9f0f8')
arrow((.485, .868), (.555, .868)); ax.text(.52, .89, 'fit', ha='center', va='bottom', fontsize=7.5)
# GalaxyPPG container with paired devices
box(.03, .285, .94, .375, f'GalaxyPPG, n = {ng}', face='#fbfcfd', hy=.022)
ax.text(.5, .305, 'Same people and windows, opposite wrists; Polar H10 ECG', ha='center', va='bottom', fontsize=7.5, color=TXT)
box(.065, .39, .37, .165, 'GalaxyPPG E4', 'Empatica E4', face='white')
box(.565, .39, .37, .165, 'GalaxyPPG GW5', 'Galaxy Watch 5', face='white')
arrow((.44, .472), (.56, .472)); ax.text(.50, .495, r'$\Delta_{\mathrm{device}}$', ha='center', va='bottom', fontsize=8)
# cohort contrast: DaLiA E4 -> GalaxyPPG E4 (solid); frozen transfer (dashed)
arrow((.25, .75), (.25, .56)); ax.text(.235, .605, r'$\Delta_{\mathrm{cohort}}$', ha='right', va='center', fontsize=8,
                                       bbox=dict(facecolor='#fbfcfd', edgecolor='none', pad=.6))
arrow((.765, .75), (.765, .662), ls=(0, (3, 2)))
ax.text(.78, .708, 'applied to\nboth arms', ha='left', va='center', fontsize=7, color='#414b59', linespacing=1.05,
        bbox=dict(facecolor='#fbfcfd', edgecolor='none', pad=.4))
# WESAD exploratory
box(.03, .085, .94, .155, f'WESAD, n = {nw} (exploratory)', 'Empatica E4, RespiBAN ECG; stationary windows only', face='#f7f7f7', edge='#8a94a3')
ax.text(.5, .022, r'$\Delta_{\mathrm{total}}$ = GW5 $-$ DaLiA.  Solid: contrasts; dashed: frozen transfer', ha='center', va='bottom', fontsize=7, color=TXT)
save(fig, 'fig1_design')

