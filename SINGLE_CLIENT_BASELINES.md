# Corrected single-client comparison

The earlier orange curve used a centralized classifier trained on ALL clients'
pooled training examples. That is not the intended sample-matched single-client
baseline. Existing centralized results are preserved, but the new comparison
replaces them with independent local representation learning.

For every original client j, learn a separate B_j and H_j from exactly its n_j
training examples. No gradients, moment matrices, representations, or head
parameters are averaged across clients. Each model uses its OWN validation
examples for ridge and checkpoint selection, and its OWN test examples for
evaluation. Final accuracy averages client accuracies equally, as in the
federated curve. Micro accuracy and the client tenth percentile are also saved.

The frozen encoder and original fixed affine feature preprocessing are common
to both methods. They are reused, not retrained. In particular, the scratch
encoder was already pretrained centrally on 50% of the target training examples;
the new comparison isolates collaboration in downstream linear adaptation,
not the availability of that pretrained encoder or preprocessing.

## Start inside the server screen session

```bash
cd ~/underparameterized_rep_learning
git pull --ff-only
bash retrain_single_clients.sh
```

The launcher uses the absolute fedrep Python path and /tmp for multiprocessing
compatibility. It reads the completed four-encoder suite at
/mnt/t7shield/dz2478/rep-learning/all-model-training.
It inherits all dimensions, seeds, rounds, learning rate, ridge grid, partitions
and frozen encoders from the original federated sweeps. No federated training,
encoder training, or timing replay is repeated.

The default device is CUDA and the computational client batch is 16. A batch
only executes independent matrix operations together; it does not share data
or update information between models. An isolation test checks this property.
For less GPU memory use a smaller batch size on a fresh --output, for example:

```bash
bash retrain_single_clients.sh --client-batch-size 8 \
  --output /mnt/t7shield/dz2478/rep-learning/single-client-batch8
```

The original 500-round budget and two ridge candidates are used per independent
client model. This is substantial computation for 1000 FEMNIST writers, four
encoders and three initialization seeds; it is not a plotting-only change.
Per-client eigenspaces are computed once per seed, cached, and reused across k.

## Resume and checkpoint contents

Repeat the SAME command after interruption. Finished client batches at a given
k/seed are reused; an interrupted batch/dimension restarts. Do not run two
processes writing the same output. Changing the batch size changes checkpoint
boundaries and requires a new output directory.

Results default to all-model-training/single-client/.
Each sweeps/ENCODER_DATASET directory includes:

- config.json with source hashes and selection protocol;
- partition_DATASEED.json with original client identities and split sizes;
- initial_DATASEED_SEED_BATCH.npz containing per-client moment eigenvectors;
- clients_DATASEED_SEED_K_BATCH.npz with client IDs, local bases and heads,
  local validation scores, selected rounds/ridges, test accuracies and counts;
- metrics.csv with macro/micro/tenth-percentile results for every k and seed.

At k=d the stored basis_kind is identity; heads are the effective full-space
classifiers, so no redundant identity basis is saved for every client.
Checkpoints are saved for selected local models, not every optimization round.
The full FEMNIST grid can use tens of GB because every client has its own basis;
keep outputs on the external drive.

The root metrics.csv combines the eight encoder/dataset runs. complete.json
records its hash and the original federated analysis hash. Original federated
metrics, checkpoints, timing samples and centralized results are not modified.

## Full-dimensional check and validation selection

For a fixed ridge value and fixed encoder/preprocessing, k=d reduces both
methods to the SAME local ridge solution on the SAME samples. Tests compare
the independently fitted full-space heads to the federated implementation.

The old federated sweep selected a common ridge using aggregate validation
accuracy. Independent clients instead select their own ridge using their own
validation examples. Therefore final selected test accuracies can differ at
k=d when the selected ridge differs. Equality of complete curves at k=d is not
forced or fabricated. Match the ridge value before interpreting an endpoint
difference as a training discrepancy.

Initialization is the same cross-moment estimator applied to one client alone;
its shuffle seed depends only on initialization seed and original client index.
The initial basis never uses a representation learned by other clients.
Statistics and updates are computed in float64 as in the original sweep.

## Figures

The launcher automatically generates:

- single-client/figures/dinov2_three_panels.png and .pdf
- single-client/figures/ibot_three_panels.png and .pdf
- single-client/figures/dinov3_three_panels.png and .pdf
- single-client/figures/target-vit_three_panels.png and .pdf

Accuracy has federated and corrected Single client curves with conditional 95%
Student t intervals across initialization seeds. Accuracy keeps semilog-x.
Time and payload show the original federated curves only. Single-client timings
are not needed or fabricated for the figures. The old centralized baseline,
if plotted separately, is now labeled Centralized (all data).

To restyle/regenerate after the corrected runs finish, without any training:

```bash
/home/dz2478/miniconda3/envs/fedrep/bin/python plot_all_models.py \
  --suite /mnt/t7shield/dz2478/rep-learning/all-model-training \
  --single-client-results /mnt/t7shield/dz2478/rep-learning/all-model-training/single-client \
  --plot-only
```

Copy new figures to the Mac using:

```bash
scp -r \
  dz2478@128.59.149.184:/mnt/t7shield/dz2478/rep-learning/all-model-training/single-client/figures/. \
  ~/Desktop/federated-results/
```

CPU validation covers model isolation, equivalence of batched and individual
execution, absence of test-label use in selection, full-space fixed-ridge
equivalence, small CIFAR and FEMNIST integrations, checkpoint resume and corrected
plot rendering. Full server-scale CUDA training remains to be performed.
