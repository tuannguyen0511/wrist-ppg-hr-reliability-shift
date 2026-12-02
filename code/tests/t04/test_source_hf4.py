"""HF4 regression: T03 source CSV has no arm; T03B CSV does.

Synthetic DataFrames only. No GalaxyPPG signals, model fitting or HR files.
"""
import unittest
import pandas as pd
from statistics import harmonize_locked_source_summaries, get_locked_source_point

METHODS=['NONE','ACC','PPG_SQI','COMBINED']
SCOPES=['ALL','STEADY']


def fixtures():
    t03 = pd.DataFrame([
        dict(method=method,scope=scope,coverage_at_tau=(.8 if method!='NONE' else float('nan')),
             p90_bpm=40.+i+10*j,subjects=15)
        for j,scope in enumerate(SCOPES) for i,method in enumerate(METHODS)
    ])
    t03b = pd.DataFrame([
        dict(arm=arm,method=method,scope=scope,coverage_at_tau=(.8 if method!='NONE' else float('nan')),
             p90_bpm=10.+i+10*j,subjects=15)
        for j,scope in enumerate(SCOPES)
        for arm in ['WELCH','CNN']
        for i,method in enumerate(['MOSCATO_ADAPT'] if arm=='WELCH' else METHODS+['MOSCATO_ADAPT'])
    ])
    return t03,t03b


class TestHF4FrozenSourceSchema(unittest.TestCase):
    def test_20_locked_source_lookups_and_unchanged_input_values(self):
        a,b=fixtures();a_before=a.copy(deep=True);b_before=b.copy(deep=True)
        merged=harmonize_locked_source_summaries(a,b)
        self.assertEqual(len(merged),len(a)+len(b))
        for scope in SCOPES:
            for arm in ['WELCH','CNN']:
                for method in METHODS+['MOSCATO_ADAPT']:
                    subset=merged[(merged.arm==arm)&(merged.scope==scope)&(merged.method==method)]
                    self.assertEqual(len(subset),1,(arm,method,scope))
                    val=get_locked_source_point({'summary':merged},arm,method,'E2',scope)
                    self.assertAlmostEqual(val,subset.iloc[0].p90_bpm)
        pd.testing.assert_frame_equal(a,a_before)
        pd.testing.assert_frame_equal(b,b_before)
        self.assertEqual(set(merged[merged.method.eq('NONE')].arm),{'WELCH','CNN'})

    def test_duplicate_merged_key_fails(self):
        a,b=fixtures()
        b=pd.concat([b,b.iloc[[0]]],ignore_index=True)
        with self.assertRaisesRegex(RuntimeError,'FROZEN_SOURCE_DUPLICATE_ARM_SCOPE_METHOD'):
            harmonize_locked_source_summaries(a,b)

    def test_wrong_t03_arm_column_fails(self):
        a,b=fixtures();a['arm']='CNN'
        with self.assertRaisesRegex(RuntimeError,'T03_FROZEN_SOURCE_UNEXPECTED_ARM_COLUMN'):
            harmonize_locked_source_summaries(a,b)

    def test_bad_t03b_schema_fails(self):
        a,b=fixtures();b=b.drop(columns=['arm'])
        with self.assertRaisesRegex(RuntimeError,'T03B_FROZEN_SOURCE_MISSING_ARM_COLUMN'):
            harmonize_locked_source_summaries(a,b)


if __name__ == '__main__':
    unittest.main()
