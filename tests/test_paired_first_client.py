import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from fedrepr.core import Client
from plot_all_models import atomic_json,digest,write_rows
import evaluate_paired_first_client as paired


class PairedEvaluationTests(unittest.TestCase):
    def test_uses_first_classifier_and_same_test_data(self):
        rng=np.random.default_rng(12)
        def split(n):
            return rng.normal(size=(n,4)),np.eye(3)[rng.integers(0,3,n)]
        client=Client(*split(20),*split(6),*split(9))
        with tempfile.TemporaryDirectory() as temporary:
            suite=Path(temporary)/"suite"
            (suite/"analysis").mkdir(parents=True)
            source=Path(temporary)/"fed"
            source.mkdir()
            config=dict(data_seeds=[0],init_seeds=[0],dimensions=[2,4],dataset="cifar10")
            atomic_json(source/"config.json",config)
            source_rows=[dict(data_seed=0,seed=0,k=k,ridge=.01) for k in [2,4]]
            write_rows(source/"metrics.csv",source_rows)
            local=suite/"first-client-training"
            folder=local/"sweeps/dinov2_cifar10"
            folder.mkdir(parents=True)
            atomic_json(local/"config.json",dict(experiment="train-first-client-only"))
            atomic_json(folder/"config.json",dict(participating_clients=1,
                source_config_sha256=digest(source/"config.json"),
                source_metrics_sha256=digest(source/"metrics.csv")))
            original=[]; local_rows=[]
            expected={}
            for k in [2,4]:
                fed=(paired.ridge_solution(client,.01) if k==4 else rng.normal(size=(4,3)))
                head=(paired.ridge_solution(client,.1) if k==4 else rng.normal(size=(k,3)))
                basis=np.eye(4)[:,:k]
                weights=head if k==4 else basis@head
                np.savez(source/f"model_0_0_{k}.npz",
                         weights=np.stack([fed,100*rng.normal(size=(4,3))]))
                np.savez(folder/f"model_0_0_{k}.npz",heads=head[None],
                         basis=basis[None],basis_kind="identity" if k==4 else "local",
                         client_ids=["first"])
                common=dict(encoder="dinov2",dataset="cifar10",data_seed=0,seed=0,k=k)
                original.append(dict(**common,scenario="federated",test_macro=.001,
                                     mean_round_seconds=.25,communication_bytes=100))
                local_rows.append(dict(**common,scenario="independent",clients=1,
                    client_id="first",ridge=.1,test_macro=paired.accuracy(client,weights)))
                expected[k]=paired.accuracy(client,fed)
            write_rows(suite/"analysis/three_panel_metrics.csv",original)
            analysis_hash=digest(suite/"analysis/three_panel_metrics.csv")
            atomic_json(suite/"analysis/complete.json",dict(metrics_sha256=analysis_hash))
            write_rows(local/"metrics.csv",local_rows)
            atomic_json(local/"complete.json",dict(metrics_sha256=digest(local/"metrics.csv"),
                                                  federated_analysis_sha256=analysis_hash))
            atomic_json(suite/"experiments.json",[dict(encoder="dinov2",dataset="cifar10",
                scenario="federated",folder=str(source))])
            with patch("sys.argv",["evaluate_paired_first_client.py","--suite",str(suite)]),patch.object(
                    paired,"load_first_client",return_value=(client,"first")),patch.object(
                    paired,"render") as render:
                paired.main()
            rows=render.call_args.args[0]
            for row in rows:
                self.assertEqual(row["test_examples"],9)
                if row["scenario"]=="federated":
                    self.assertEqual(row["test_macro"],expected[row["k"]])
                    self.assertEqual(float(row["mean_round_seconds"]),.25)
            checks=json.loads((suite/"paired-first-client/full_dimension_checks.json").read_text())
            self.assertFalse(checks[0]["same_selected_ridge"])
            self.assertLess(checks[0]["federated_max_weight_error"],1e-12)


if __name__=="__main__":
    unittest.main()
