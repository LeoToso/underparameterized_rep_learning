# Fresh experiment with exactly one participating client

This supersedes the all-clients independent baseline when the requested
single-client setting is the FIRST original client only.

Run inside a screen session:

```bash
cd ~/underparameterized_rep_learning
git pull --ff-only
bash train_first_client.sh
```

Stop any old retrain_single_clients.sh process first. This new command does not
read, extract, or reuse the independent-model checkpoints from that job.
It initializes and trains B_1 and H_1 using only the first client's training data,
selects ridge/round using only its validation data, and evaluates on its test data.
It repeats for each original k and initialization seed, for all four encoders
and both datasets. Defaults inherited from the completed federated suite are
17 dimensions, seeds 0/1/2, 500 rounds and the same ridge candidate grid.
There is one participating client, not a computational batch of 16.

The first client is index zero in partition_DATASEED.json of the original source.
For FEMNIST this is the first selected writer, not the lexicographically smallest
writer in the whole dataset. Client identity and sample counts are logged.
The original partition is reconstructed so it does not change when n changes.
Reconstructing that partition can read other clients' metadata/cached embeddings;
no other client's samples reach initialization, loss, gradient or model selection.

The SAME frozen encoder and SAME fixed feature centering/scaling from the
federated comparison are retained as common input preprocessing. No encoder is
retrained. The scratch encoder remains the common centrally pretrained encoder.
Thus this comparison concerns downstream representation learning with one client.

The new run writes to:

all-model-training/first-client-training/

Models are fresh for this new output directory. --resume only reuses completed
points of THIS new one-client experiment if the command is repeated; it never
imports the prior independent/pooled/federated bases or classifiers.
Use --output with a new path if another fresh repetition is desired.

Each sweeps/ENCODER_DATASET/model_DATASEED_SEED_K.npz saves one client's basis
and head, its chosen ridge/round, validation and test scores, and client ID.
At k=384 the basis is identity and the head is the full-space classifier.
metrics.csv records clients=1 at every point. Seed confidence intervals average
only repeated initialization runs for that fixed first client; there is no
averaging over the other clients.

Figures are generated automatically in first-client-training/figures/.
The single-client accuracy curve is the first client's result. As requested,
existing FEDERATED curves remain the original averages across all clients.
Those two curves therefore describe different evaluation populations; they are
not a paired first-client test comparison. Time and payload remain federated only.
The code does not force the full-dimensional aggregate curves to agree.

Regenerate figures without training:

```bash
/home/dz2478/miniconda3/envs/fedrep/bin/python plot_all_models.py \
  --suite /mnt/t7shield/dz2478/rep-learning/all-model-training \
  --single-client-results /mnt/t7shield/dz2478/rep-learning/all-model-training/first-client-training \
  --plot-only
```

The launcher uses Python from fedrep and /tmp, with log:
/mnt/t7shield/dz2478/rep-learning/first-client-training.log.
Repeat bash train_first_client.sh to resume after interruption.
