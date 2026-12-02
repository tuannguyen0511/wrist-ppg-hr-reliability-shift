import pathlib,tempfile,hashlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'/'t03b'))
from common import ck_write,ck_verified,sha

class TestResume(unittest.TestCase):
    def test_checkpoint_version_and_immutability(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'S1.npy';meta={'id':'S1','script':'123'}
            self.assertTrue(ck_write(p,b'abc',meta))
            dig=sha(p)
            self.assertTrue(ck_verified(p,meta))
            self.assertFalse(ck_write(p,b'abc',meta))
            self.assertEqual(sha(p),dig)
            with self.assertRaisesRegex(RuntimeError,'CHECKPOINT_VERSION_MISMATCH'):
                ck_verified(p,{'id':'S2','script':'123'})
            p.write_bytes(b'altered')
            with self.assertRaisesRegex(RuntimeError,'CHECKPOINT_VERSION_MISMATCH'):
                ck_verified(p,meta)

if __name__=='__main__':unittest.main()
