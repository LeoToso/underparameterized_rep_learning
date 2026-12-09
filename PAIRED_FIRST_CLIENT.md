# Paired accuracy evaluation on the first client

Both accuracy curves now use exactly the first original client's test examples.
The federated classifier is weights[0] from its saved model_DATASEED_SEED_K.npz.
The independent classifier comes from the fresh first-client-training run.
The script does not rerun encoder training or alternating optimization.

Run on the server:

```bash
cd ~/underparameterized_rep_learning
git pull --ff-only
bash evaluate_paired_first_client.sh
```

The command uses the working fedrep Python environment, reads original cached
embeddings and the fixed source preprocessing, and checks client identities,
partition sizes, result grids and provenance. It reevaluates the independent
scores to ensure the same test data reproduce the saved results.

Output defaults to:

/mnt/t7shield/dz2478/rep-learning/all-model-training/paired-first-client/

metrics.csv contains paired accuracies and the original federated cost values.
figures/ has PNG/PDF figures for all four encoders plus confidence_intervals.csv.
evaluation.json records the client IDs and sample counts. No existing models,
results or figures are overwritten.

full_dimension_checks.json contains a fixed-ridge numerical check at k=d:
the saved federated head must equal the first client's ridge solution at the
federated-selected ridge, and the independent head must equal its ridge solution
at the locally selected ridge. A failed check stops evaluation with an error.
The diagnostic recomputes only these small closed-form reference solves; it does
not change any trained model. If selected ridge values differ, final accuracies
may differ even though fixed-ridge equivalence passes.

The time and payload columns remain the measured/estimated costs of the full
federated run. Only the accuracy population changes from all clients to client 1.
The orange accuracy is still averaged over initialization seeds of that fixed
client, never over other clients. Intervals are conditional on that test set.

To copy the figures, run on the Mac:

```bash
scp -r \
  dz2478@128.59.149.184:/mnt/t7shield/dz2478/rep-learning/all-model-training/paired-first-client/figures/. \
  ~/Desktop/federated-results/
```

CPU tests verify the first federated classifier is selected, both accuracies use
the same test set, aggregate accuracy is replaced, cost values stay unchanged,
and fixed-ridge checks pass even when the selected ridge values differ.
