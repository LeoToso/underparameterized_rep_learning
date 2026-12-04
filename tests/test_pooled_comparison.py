"""Small checks for pooled training with original-client evaluation."""

import unittest
from unittest.mock import patch
import numpy as np
import torch

from fedrepr.core import Client, evaluate
from fedrepr.embedding_sweep import pool_clients, scoring_weights, fit_candidates
from benchmark_and_plot import communication_bytes


class PooledComparisonTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(31)
        self.clients=[]
        for n in (9,17,25):
            def split(count):
                return rng.normal(size=(count,4)),np.eye(3)[rng.integers(0,3,count)]
            self.clients.append(Client(*split(n),*split(5),*split(7)))

    def test_pool_preserves_all_examples_and_splits(self):
        pooled=pool_clients(self.clients)
        self.assertEqual(len(pooled),1)
        for field in ("x","y","vx","vy","tx","ty"):
            np.testing.assert_array_equal(getattr(pooled[0],field),
                np.concatenate([getattr(c,field) for c in self.clients]))

    def test_shared_classifier_scores_original_clients(self):
        weights=np.arange(12,dtype=float).reshape(1,4,3)
        broadcast=scoring_weights(weights,self.clients)
        result=evaluate(self.clients,broadcast,"test",True)
        reference=np.mean([evaluate([c],weights,"test",True)["macro"]
                           for c in self.clients])
        self.assertAlmostEqual(result["macro"],reference)

    def test_validation_uses_original_partitions(self):
        pooled=pool_clients(self.clients)
        with patch("fedrepr.embedding_sweep.evaluate",wraps=evaluate) as score:
            result=fit_candidates(pooled,np.eye(4)[:,:2],1,.03,[.01],
                                  torch.device("cpu"),1,
                                  evaluation_clients=self.clients)
        self.assertEqual(result["weights"].shape,(1,4,3))
        for call in score.call_args_list:
            self.assertIs(call.args[0],self.clients)
            self.assertEqual(len(call.args[1]),len(self.clients))
            self.assertEqual(call.args[2],"val")

    def test_federated_payload_is_linear_in_k(self):
        self.assertEqual(communication_bytes(30,384,8,8),
                         2*communication_bytes(30,384,4,8))


if __name__=="__main__":
    unittest.main()
