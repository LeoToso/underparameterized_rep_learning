import unittest
import numpy as np
import torch

from fedrepr.core import Client
from fedrepr.embedding_sweep import fit_candidates
from fedrepr.independent_sweep import local_initializations, fit_independent_batch


class IndependentClientTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.clients = []
        for n, nv in ((21, 5), (33, 9)):
            def split(count):
                return rng.normal(size=(count, 6)), np.eye(3)[rng.integers(0, 3, count)]
            self.clients.append(Client(*split(n), *split(nv), *split(8)))
        self.device = torch.device("cpu")

    def fit(self, clients, vectors, k=2, ridges=(.01, .1)):
        return fit_independent_batch(clients, vectors, k, 3, .03, ridges,
                                     self.device, 1)

    def test_other_clients_do_not_change_local_model(self):
        a, b = self.clients
        vectors = local_initializations(self.clients, 0, [0, 1], self.device)
        result = self.fit(self.clients, vectors)
        changed = Client(b.x * 8, np.roll(b.y, 1, axis=1), b.vx * 3,
                         np.roll(b.vy, 1, axis=1), b.tx, b.ty)
        other_vectors = local_initializations([a, changed], 0, [0, 1], self.device)
        other = self.fit([a, changed], other_vectors)
        np.testing.assert_allclose(vectors[0], other_vectors[0])
        for field in ("heads", "basis", "ridge", "selected_round", "validation"):
            np.testing.assert_allclose(result[field][0], other[field][0], atol=1e-12)

    def test_batch_matches_one_client_at_a_time(self):
        vectors = local_initializations(self.clients, 2, [0, 1], self.device)
        together = self.fit(self.clients, vectors)
        for i, client in enumerate(self.clients):
            alone = self.fit([client], vectors[i:i+1])
            for field in ("heads", "basis", "ridge", "selected_round", "validation"):
                np.testing.assert_allclose(together[field][i], alone[field][0], atol=1e-12)

    def test_test_labels_do_not_select_parameters(self):
        vectors = local_initializations(self.clients, 3, [0, 1], self.device)
        result = self.fit(self.clients, vectors)
        changed = [Client(c.x, c.y, c.vx, c.vy, c.tx, np.roll(c.ty, 1, axis=1))
                   for c in self.clients]
        other = self.fit(changed, vectors)
        for field in ("heads", "basis", "ridge", "selected_round", "validation"):
            np.testing.assert_array_equal(result[field], other[field])

    def test_full_dimension_matches_federated_for_fixed_ridge(self):
        rng = np.random.default_rng(8)
        basis = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        reference = fit_candidates(self.clients, basis, 3, .03, [.01],
                                   self.device, 1)
        independent = self.fit(self.clients, None, k=6, ridges=(.01,))
        self.assertIsNone(independent["basis"])
        np.testing.assert_allclose(reference["weights"], independent["heads"], atol=1e-10)
        np.testing.assert_array_equal(independent["selected_round"], [0, 0])


if __name__ == "__main__":
    unittest.main()
