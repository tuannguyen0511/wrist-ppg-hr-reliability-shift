"""T04-HF5 regression tests use only synthetic checkpoint JSON files."""
from __future__ import annotations
import json,os,pathlib,tempfile,unittest
from unittest.mock import patch
from locked import ck_check,ck_save,sha

# Import helper without requiring real project G2 files.
import importlib.util
HELPER=pathlib.Path(__file__).resolve().parents[2]/'hf5_resume_check.py'
spec=importlib.util.spec_from_file_location('hf5_resume_check',HELPER)
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)

class TestHF5Checkpoint(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=pathlib.Path(self.temp.name)/'P02.json'
        self.meta=dict(project='NCHU_5090_A01',task='NCHU_5090_A01-T04',subject='P02',
                       g2_lock='a'*64,script_sha256='b'*64,polarity=('ppg',1),
                       t02_registry_sha256='c'*64)
        self.data=b'{"primary":[],"spol":[],"source_paths":[]}\n'
    def test_json_list_tuple_roundtrip_without_changing_manifest(self):
        self.assertTrue(ck_save(self.path,self.data,self.meta))
        old_manifest=self.path.with_name('P02.json.manifest.json').read_bytes()
        old_sha=sha(self.path)
        self.assertTrue(ck_check(self.path,self.meta))
        self.assertFalse(ck_save(self.path,self.data,self.meta))
        self.assertEqual(old_manifest,self.path.with_name('P02.json.manifest.json').read_bytes())
        self.assertEqual(old_sha,sha(self.path))
        self.assertEqual(json.loads(old_manifest)['metadata']['polarity'],['ppg',1])
    def test_polarity_actual_value_cannot_change(self):
        ck_save(self.path,self.data,self.meta)
        with self.assertRaisesRegex(RuntimeError,'CHECKPOINT_VERSION_MISMATCH'):
            ck_check(self.path,{**self.meta,'polarity':('ppg',-1)})
    def test_g2_and_registry_provenance_cannot_change(self):
        ck_save(self.path,self.data,self.meta)
        for key in ('g2_lock','script_sha256','t02_registry_sha256','subject'):
            with self.subTest(key=key):
                with self.assertRaisesRegex(RuntimeError,'CHECKPOINT_VERSION_MISMATCH'):
                    ck_check(self.path,{**self.meta,key:'BAD'})
    def test_payload_corruption_is_fatal(self):
        ck_save(self.path,self.data,self.meta)
        self.path.write_bytes(self.data+b'altered')
        with self.assertRaisesRegex(RuntimeError,'CHECKPOINT_VERSION_MISMATCH'):
            ck_check(self.path,self.meta)
    def test_strict_resume_never_creates_missing_checkpoint(self):
        with patch.dict(os.environ,{'T04_HF5_STRICT_RESUME':'1'}):
            with self.assertRaisesRegex(RuntimeError,'HF5_CHECKPOINT_MISSING_NO_REPROCESS'):
                ck_check(self.path,self.meta)
            with self.assertRaisesRegex(RuntimeError,'HF5_NEW_CHECKPOINT_PROHIBITED'):
                ck_save(self.path,self.data,self.meta)
        self.assertFalse(self.path.exists())
    def test_23_synthetic_checkpoints_with_strict_provenance(self):
        root=pathlib.Path(self.temp.name);folder=root/'outputs/T04/checkpoints'
        folder.mkdir(parents=True)
        common={k:v for k,v in self.meta.items() if k!='subject'}
        common['polarity']=['ppg',1]
        for sub in helper.SUBJECTS:
            p=folder/(sub+'.json');p.write_bytes(self.data)
            p.with_name(p.name+'.manifest.json').write_text(json.dumps({'metadata':{**common,'subject':sub},'sha256':sha(p)}))
        self.assertTrue(helper.check_records(root,common))
        p=folder/'P22.json';p.write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError,'HF5_CHECKPOINT_CONTENT_SHA256_FAIL:P22'):
            helper.check_records(root,common)
    def test_schema_quote_strict(self):
        self.assertEqual(helper.schema_polarity('GW5_PPG_COLUMN=ppg\nGW5_POLARITY=1\n'),['ppg',1])
        with self.assertRaises(RuntimeError):helper.schema_polarity('GW5_PPG_COLUMN=ppg\nGW5_POLARITY=1\nGW5_POLARITY=-1\n')

if __name__=='__main__':unittest.main()
