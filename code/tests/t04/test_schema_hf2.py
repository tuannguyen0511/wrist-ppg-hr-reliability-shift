"""HF2 synthetic, header-only tests. No GalaxyPPG source file is accessed."""
from __future__ import annotations
import pathlib,tempfile,unittest
from signals import schema_audit

class TestT04SchemaHF2(unittest.TestCase):
 def make(self,root,readme,ppg_header):
  (root/'README.md').write_text(readme,encoding='utf8')
  hdr={('e4','BVP'):'timestamp,value',('e4','ACC'):'timestamp,x,y,z',
       ('galaxy','PPG'):ppg_header,('galaxy','ACC'):'timestamp,x,y,z',
       ('polar','ECG'):'phoneTimestamp,value'}
  paths={}
  for (dev,sig),header in hdr.items():
   p=root/(dev+'_'+sig+'.csv');p.write_text(header+'\nNOT_A_VALID_DATA_ROW\n',encoding='utf8')
   paths[dev,sig]=p.name
  return paths
 def test_green_led_is_not_named_csv_green_column(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch: green-wavelength PPG signal, timestamp in ms.\n',
                   'dataReceived,timestamp,ppg,status')
   cfg,quote=schema_audit(root,names)
   self.assertEqual(cfg['ppg_column'],'ppg')
   self.assertIn('GREEN_IS_WAVELENGTH_NOT_FIELD',quote)
   self.assertIn("galaxy/PPG: ['dataReceived', 'timestamp', 'ppg', 'status']",quote)
 def test_explicit_green_field_selects_green(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch PPG uses green LED. The green column contains PPG.\n',
                   'dataReceived,timestamp,green,ppg,status')
   cfg,_=schema_audit(root,names)
   self.assertEqual(cfg['ppg_column'],'green')
 def test_mismatched_explicit_green_field_is_blocked(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch PPG: the green column contains data.\n',
                   'dataReceived,timestamp,ppg,status')
   with self.assertRaisesRegex(RuntimeError,'GREEN_FIELD_MISSING_IN_CSV'):
    schema_audit(root,names)
 def test_no_documented_ppg_field_is_blocked(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch green-LED PPG data.\n',
                   'dataReceived,timestamp,unverified_channel,status')
   with self.assertRaisesRegex(RuntimeError,'DOCUMENTED_CHANNEL_ABSENT_IN_CSV'):
    schema_audit(root,names)
 def test_unmentioned_field_is_blocked(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch timestamp and ACC units; no optical columns documented.\n',
                   'dataReceived,timestamp,ppg,status')
   with self.assertRaisesRegex(RuntimeError,'FIELD_NOT_DOCUMENTED_IN_README'):
    schema_audit(root,names)
 def test_schema_does_not_open_signal_values(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   names=self.make(root,'GalaxyWatch PPG green optical channel; green wavelength.\n',
                   'dataReceived,timestamp,ppg,status')
   cfg,_=schema_audit(root,names)
   self.assertEqual(cfg['ppg_column'],'ppg')

if __name__=='__main__':unittest.main()
