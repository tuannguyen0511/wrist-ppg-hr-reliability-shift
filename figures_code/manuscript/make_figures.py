#!/usr/bin/env python3
"""Rebuild the six manuscript figures from the aggregate tables shipped in results/.

Usage, from the repository root: python figures_code/manuscript/make_figures.py OUTPUT_DIR
Needs numpy and matplotlib.
"""
import shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results'
out = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    data = Path(tmp) / 'data'
    shutil.copytree(RESULTS, data)
    shutil.copy(data / 'T05/tables/T1_cohorts_windows.csv', data / 'T05')
    shutil.copy(data / 'T05_HF2/tables/S9_EXPLORATORY_POST_G3.csv', data / 'T05_HF2')
    shutil.copy(HERE / 'S8_figure_subset.csv', data / 'T05_HF2/S8_EXPLORATORY_POST_G3.csv')
    for script in ('figs_v3.py', 'figs_v6_fig1.py'):  # the second script replaces Fig. 1
        subprocess.run([sys.executable, '-B', str(HERE / script), tmp, str(out)], check=True)
