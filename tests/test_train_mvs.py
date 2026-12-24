import sys, unittest, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import torch
from train_mvs import metrics,summarize,chunks,committed,write,sha,evaluate,open_data
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.trainer import Trainer

class TrainTests(unittest.TestCase):
    def test_metrics_and_empty(self):
        y=torch.tensor([1.,2.,4.]); z=torch.tensor([1.,3.,2.]); m=torch.tensor([True,True,True]); r=metrics(z,y,m)
        self.assertAlmostEqual(r['absrel'],1/3); self.assertAlmostEqual(r['rmse_relative'],(0.5/3)**.5); self.assertAlmostEqual(r['delta_125'],1/3)
        e=metrics(z,y,~m); self.assertIsNone(e['absrel']); self.assertEqual(summarize([{'m':e},{'m':r}],'m')['nonempty_samples'],1)
    def test_partial_window_and_integrity(self):
        self.assertEqual(list(chunks(range(5),2)),[[0,1],[2,3],[4]])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); e=p/'epoch_000'; e.mkdir(); f=e/'checkpoint.pt'; f.write_bytes(b'checkpoint'); write(e/'summary.json',{'epoch':0,'checkpoint_sha256':sha(f)}); (p/'.epoch_001.pending').mkdir()
            self.assertEqual(len(committed(p)),1); f.write_bytes(b'bad')
            with self.assertRaises(RuntimeError):committed(p)
    def test_validation_support_and_outside_range(self):
        torch.set_num_threads(min(4,torch.get_num_threads())); _,val,check,close,_=open_data(True)
        try:
            torch.manual_seed(2026); tr=Trainer(MechanicalMVS()); val[0]['in_range_mask'].zero_()
            r,rows=evaluate(tr,val,check)
            self.assertEqual(rows[0]['model_in_range']['count'],0); self.assertGreater(rows[0]['model']['count'],0); self.assertGreater(r['model']['valid_predictions'],r['model_in_range']['valid_predictions']); self.assertEqual(r['model']['valid_predictions'],r['uniform']['valid_predictions'])
            s,_=evaluate(tr,val,check); self.assertEqual(r['support_sha256'],s['support_sha256']); self.assertEqual(r['model'],s['model'])
        finally:close()
if __name__=='__main__':unittest.main()
