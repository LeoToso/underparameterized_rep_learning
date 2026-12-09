import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fedrepr.core import Client
from plot_all_models import atomic_json, digest, write_rows
import train_first_client as training


class FirstClientTrainingTests(unittest.TestCase):
    def test_fresh_single_participant_and_resume(self):
        rng=np.random.default_rng(14)
        def split(n):
            return rng.normal(size=(n,6)),np.eye(3)[rng.integers(0,3,n)]
        first=Client(*split(21),*split(5),*split(7))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            source=root/"source"
            source.mkdir()
            config=dict(data_seeds=[0],init_seeds=[0,1],dimensions=[2,6],
                encoder_metadata={},rounds=2,learning_rate=.03,ridges=[.01],
                validation_every=1,clients=30,dataset="cifar10",data=str(root/"data"))
            atomic_json(source/"config.json",config)
            write_rows(source/"metrics.csv",[
                dict(data_seed=0,seed=s,k=k) for s in [0,1] for k in [2,6]])
            atomic_json(source/"partition_0.json",
                        dict(ids=["first","other"],sizes=[[21,5,7],[100,20,20]]))
            np.savez(source/"preprocessing_0.npz",mean=np.zeros(6),scale=1.)
            suite=root/"suite"
            (suite/"analysis").mkdir(parents=True)
            entry=dict(encoder="dinov2",dataset="cifar10",scenario="federated",
                       folder=str(source))
            atomic_json(suite/"experiments.json",[entry])
            write_rows(suite/"analysis/three_panel_metrics.csv",[
                dict(encoder="dinov2",dataset="cifar10",scenario="federated",
                     data_seed=0,seed=s,k=k) for s in [0,1] for k in [2,6]])
            atomic_json(suite/"analysis/complete.json",dict(
                metrics_sha256=digest(suite/"analysis/three_panel_metrics.csv")))
            argv=["train_first_client.py","--suite",str(suite),"--device","cpu","--resume"]
            real_fit=training.fit_independent_batch
            with patch("sys.argv",argv),patch.object(training,"load_first_client",
                    return_value=(first,"first")),patch.object(training,
                    "fit_independent_batch",wraps=real_fit) as fit,patch.object(
                    training.subprocess,"run") as plot:
                training.main()
                self.assertEqual(fit.call_count,4)
                for call in fit.call_args_list:
                    self.assertEqual(len(call.args[0]),1)
                    self.assertIs(call.args[0][0],first)
                self.assertIn("--single-client-results",plot.call_args.args[0])
            output=suite/"first-client-training"
            files=sorted(output.rglob("model_*.npz"))
            self.assertEqual(len(files),4)
            for path in files:
                with np.load(path) as saved:
                    self.assertEqual(saved["heads"].shape[0],1)
                    self.assertEqual(saved["client_ids"].tolist(),["first"])
                    row=json.loads(str(saved["metrics"]))
                    self.assertEqual(row["train_examples"],21)
                    self.assertEqual(row["clients"],1)
            mtimes=[p.stat().st_mtime_ns for p in files]
            with patch("sys.argv",argv),patch.object(training,"load_first_client") as load,patch.object(
                    training,"fit_independent_batch") as fit,patch.object(training.subprocess,"run"):
                training.main()
                fit.assert_not_called()
                load.assert_not_called()
            self.assertEqual(mtimes,[p.stat().st_mtime_ns for p in files])
            args=type("Args",(),{"device":"cpu","cache":None})()
            raw=[(first.x,first.y,first.vx,first.vy,first.tx,first.ty),
                 (np.zeros((100,6)),np.zeros((100,3)),np.zeros((20,6)),
                  np.zeros((20,3)),np.zeros((20,6)),np.zeros((20,3)))]
            with patch.object(training,"images",return_value=(raw,["first","other"])):
                loaded,identity=training.load_first_client(source,config,0,args)
            self.assertEqual(identity,"first")
            np.testing.assert_array_equal(loaded.x,first.x)


if __name__=="__main__":
    unittest.main()
