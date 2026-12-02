"""T04-HF3 regression tests: forbidden HR/IBI must never be opened, even for SHA.

Only temporary invented bytes; no real GalaxyPPG or DaLiA data accessed.
"""
import contextlib
import csv
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import pipeline

DATASETS=('GalaxyPPG_zenodo14635823','PPG-DaLiA_UCI495')


class TestManifestHF3(unittest.TestCase):
    def make_fixture(self, root):
        shared=pathlib.Path(root)
        (shared/'checksums').mkdir()
        for name in DATASETS:
            folder=shared/'extracted'/name/'Dataset'/'P01'/'E4'
            folder.mkdir(parents=True)
            data={'BVP.csv': b'allowed synthetic only\n',
                  'HR.csv':b'prohibited synthetic only\n',
                  'IBI.csv':b'prohibited synthetic two\n'}
            rows=[]
            for fname,content in data.items():
                path=folder/fname
                path.write_bytes(content)
                import hashlib
                rows.append({'path':'Dataset/P01/E4/'+fname,
                             'size_bytes':len(content),
                             'sha256':hashlib.sha256(content).hexdigest()})
            with (shared/'checksums'/(name+'_extracted_manifest.tsv')).open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=['path','size_bytes','sha256'],delimiter='\t')
                w.writeheader();w.writerows(rows)
        return shared

    def test_restricted_not_opened_but_allowed_hashed(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            real_sha=pipeline.sha
            hashed=[]
            def guarded_sha(path):
                if pathlib.Path(path).name.lower() in ('hr.csv','ibi.csv'):
                    raise AssertionError('RESTRICTED_CONTENT_OPEN_ATTEMPT')
                hashed.append(str(path))
                return real_sha(path)
            capture=io.StringIO()
            with patch.object(pipeline,'sha',side_effect=guarded_sha),contextlib.redirect_stdout(capture):
                pipeline.manifest_verify(shared,'both')
            self.assertEqual(len(hashed),2)
            self.assertEqual(capture.getvalue().count('HR_IBI_METADATA_ONLY=2'),2)
            self.assertEqual(capture.getvalue().count('HR_IBI_CONTENT_SHA256=NOT_VERIFIED_BY_DESIGN'),2)

    def test_bad_allowed_file_sha_fails(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            target=shared/'extracted'/DATASETS[0]/'Dataset/P01/E4/BVP.csv'
            target.write_bytes(b'changed synthetic only\n')
            # Do not need same length to exercise original size/sha enforcement.
            with self.assertRaisesRegex(RuntimeError,'EXTRACTED_METADATA_FAIL|EXTRACTED_SHA256_FAIL'):
                pipeline.manifest_verify(shared,'both')

    def test_bad_allowed_file_equal_length_fails_sha(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            target=shared/'extracted'/DATASETS[0]/'Dataset/P01/E4/BVP.csv'
            original=target.read_bytes()
            target.write_bytes(b'X'+original[1:])
            with self.assertRaisesRegex(RuntimeError,'EXTRACTED_SHA256_FAIL'):
                pipeline.manifest_verify(shared,'both')

    def test_bad_restricted_size_fails_without_opening(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            target=shared/'extracted'/DATASETS[0]/'Dataset/P01/E4/HR.csv'
            target.write_bytes(b'X')
            real_sha=pipeline.sha
            def guarded_sha(path):
                if pathlib.Path(path).name.lower() in ('hr.csv','ibi.csv'):
                    raise AssertionError('sha of restricted file attempted')
                return real_sha(path)
            with patch.object(pipeline,'sha',side_effect=guarded_sha):
                # Do not evaluate the fallback side of the mock in this path.
                with self.assertRaisesRegex(RuntimeError,'EXTRACTED_METADATA_FAIL'):
                    pipeline.manifest_verify(shared,'both')

    def test_unlisted_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            (shared/'extracted'/DATASETS[0]/'extra.txt').write_text('x')
            with self.assertRaisesRegex(RuntimeError,'EXTRACTED_FILESET_MISMATCH'):
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.manifest_verify(shared,'both')

    def test_no_hr_ibi_content_hash_even_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            shared=self.make_fixture(d)
            # The manifest's historical SHA for an HR file differs from its
            # contents. T04 deliberately does not read that forbidden file.
            manifest=shared/'checksums'/(DATASETS[0]+'_extracted_manifest.tsv')
            content=manifest.read_text('utf8')
            lines=content.splitlines()
            for i,line in enumerate(lines):
                if '/HR.csv' in line:
                    fields=line.split('\t');fields[-1]='0'*64;lines[i]='\t'.join(fields)
            manifest.write_text('\n'.join(lines)+'\n',encoding='utf8')
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.manifest_verify(shared,'both')


if __name__=='__main__':
    unittest.main()
