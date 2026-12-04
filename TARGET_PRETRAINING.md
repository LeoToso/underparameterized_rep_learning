# Supervised target-dataset pretraining from random initialization

This is a fourth encoder experiment, alongside DINOv2, iBOT, and DINOv3.
It trains a separate ViT-S/16 from random weights for CIFAR-10 and FEMNIST.
It is centralized supervised pretraining on the target dataset, not ImageNet
pretraining and not fully federated encoder training.

The encoder uses 50% (adjustable) of each selected client's training examples,
with proportional class stratification and an exact per-client budget rounded
down (minimum one). It uses the existing client validation examples for model
selection. Test images/labels never participate in loss or checkpoint selection.
The remaining training examples are still available to the downstream linear
adaptation. Thus 50% refers to encoder training, not total experiment data.

Partitions exactly reuse fedrepr.data.images: CIFAR uses 30 Dirichlet alpha=0.3
clients, 10% of each client's training allocation for validation, and the official
test set. FEMNIST uses 1000 eligible writers, at least 128 examples per writer,
with writer-wise 60/20/20 splits. The data seed defaults to zero.
Each checkpoint records the writer/client manifest, subset indices, selected
sample count, actual fraction, training provenance, and a data fingerprint.
The downstream sweep rejects mismatched datasets, client counts, or data seeds.
Use a separately pretrained encoder for each different data partition seed.

Default training: 100 epochs, batch 64, AdamW, cosine schedule, 5 warmup epochs,
mixed precision on CUDA. CIFAR uses crop/flip augmentation; FEMNIST preserves
whole characters and uses mild affine augmentation without horizontal flipping.
Embeddings have 384 coordinates, without PCA. Three downstream initialization
seeds share the same pretrained encoder; their intervals do not measure encoder
training variability.

## Server

After the current DINOv3 GPU job finishes, run:

```bash
git pull --ff-only
conda activate fedrep
screen -S target-vit-training
```

Inside screen:

```bash
conda activate fedrep
cd ~/underparameterized_rep_learning
export REP_STORAGE=/mnt/t7shield/dz2478/rep-learning
export TMPDIR="$REP_STORAGE/tmp"
export TORCH_HOME="$REP_STORAGE/torch-cache"
mkdir -p "$TMPDIR" "$TORCH_HOME"
set -o pipefail

python -u run_target_pretraining.py \
  --data-fraction 0.50 --epochs 100 --rounds 500 \
  --device cuda --batch-size 64 \
  --output "$REP_STORAGE/target-vit-results" \
  --cache "$REP_STORAGE/target-vit-cache" \
  2>&1 | tee "$REP_STORAGE/target-vit-training.log"
```

Detach with Ctrl+A then D; reattach with screen -r target-vit-training.
This trains CIFAR's encoder and runs its sweep, then does the same for FEMNIST.
Existing CIFAR/FEMNIST files in the repository's data directory are required.
There is no ImageNet download. Run --dry-run first to print the planned commands.
Change --data-fraction to adjust encoder training data. Use a new output directory
for changes in fraction/epochs/seed/settings.

To continue an interrupted experiment, repeat the command with --resume and use
tee -a. Encoder training resumes last.pt at epoch boundaries; an interrupted
epoch restarts. Completed downstream dimension/initialization points are reused.
The epoch budget must stay unchanged when resuming.

## Results and plots

The runner saves separate cifar10-pretrain/best.pt and femnist-pretrain/best.pt,
plus last.pt, history.json, config.json, and partition.json. It then freezes each
encoder, discards its training classifier, and runs moment initialization and
alternating linear representation/head updates over:
2,4,6,8,10,16,24,32,40,48,56,64,96,128,192,256,384.
The existing full-dimensional direct-ridge shortcut remains at k=384.

For checkpoint-loader compatibility the sweep folders and CSV encoder key use
the legacy name imagenet-vit. Their metadata explicitly says target_dataset,
and the accuracy plot labels them Target-trained ViT (50%). Do not describe
these checkpoints as ImageNet pretrained.

After both sweeps finish, the runner creates figures/encoder_comparison.png
and .pdf with CIFAR and FEMNIST panels and conditional 95% confidence intervals.
To regenerate:

```bash
python plot_embedding_comparison.py \
  --results /mnt/t7shield/dz2478/rep-learning/target-vit-results \
  --encoders imagenet-vit
```

These commands retain the original federated client setting. A pooled-client
comparison is separate work and is not enabled by this runner.

Local validation: synthetic CIFAR parquet and FEMNIST writer fixtures check
partition and subset reproducibility and budget; a small CPU ViT training run
checks checkpoint writing, resume, and 384-dimensional frozen embeddings.
Actual dataset accuracy and CUDA training must be established on the server.
