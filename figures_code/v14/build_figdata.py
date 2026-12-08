"""Assemble the corrected aggregate inputs for the figure script (copies and concatenation only)."""
import shutil, pandas as pd, pathlib as pl
D=pl.Path('manuscript_prep/v12/figdata/data'); A=pl.Path('outputs/H02/A/corr'); H=pl.Path('outputs/H01/corr_root/outputs')
for src,dst in [(H/'T04_HF6/endpoints_primary.csv','T04_HF6'),(H/'T04_HF6/grid_81.csv','T04_HF6'),(pl.Path('outputs/T05/tables/T1_cohorts_windows.csv'),'T05'),
                (H/'T03/risk_coverage_source.csv','T03'),(H/'T04/risk_coverage_galaxy.csv','T04'),
                (A/'X04/B_contrasts.csv','X04'),(A/'X04/B_sensitivity.csv','X04'),(A/'X04/availability_summary.csv','X04')]:
    (D/dst).mkdir(parents=True,exist_ok=True); shutil.copyfile(src,D/dst/src.name)
(D/'T05_HF2').mkdir(exist_ok=True)
for name,files in {'S8':['X1_levels','X1_81point_ranges','X1_cohort_contrasts','X1_exclusion_counts','X1_per_group_device'],
                   'S9':['X2_discrimination','X2_calibration','X2_delta_device_paired','X2_auroc_ranges_81']}.items():
    t=pd.concat([pd.read_csv(A/'X01_HF1'/f'{f}.csv',dtype=str).assign(source_table=f) for f in files],ignore_index=True)
    t.to_csv(D/'T05_HF2'/f'{name}_EXPLORATORY_POST_G3.csv',index=False)
print('OK')
