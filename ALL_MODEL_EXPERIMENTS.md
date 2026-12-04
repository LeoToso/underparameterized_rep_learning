# Four encoders, pooled controls, and three-panel figures

Run from the repository using the working Python 3.11 fedrep environment.
No ImageNet data is needed. target-vit means a separate supervised encoder
trained from random weights on 50% of each target dataset's training split.

Each encoder produces one PNG and PDF with 2 rows (CIFAR, FEMNIST) and 3 columns:
accuracy, alternating-update time per round, and modeled communication payload.
Every panel includes federated and single-client (pooled) curves. Accuracy and
time have pointwise 95% Student t intervals across downstream initialization
seeds, conditional on the fixed partition and encoder checkpoint. They do not
measure data-partition or encoder-pretraining uncertainty.

## Run on the server

Let the existing DINOv3 and target-ViT jobs finish before using their result
directories as completed sources. Do not run two writers on the same output.
The runner checks that supplied source sweeps are complete and match the grid.
It reads source results without changing them.

```bash
cd ~/underparameterized_rep_learning
git pull --ff-only
screen -S all-model-comparison
```

Inside screen:

The short command for the current server paths is:

```bash
bash run_all_models.sh
```

Repeat that same command to resume. For a plan only:
bash run_all_models.sh --dry-run.
The wrapper fixes the Python path and temporary-directory settings. Set
REP_PYTHON or REP_STORAGE to override their defaults. The expanded equivalent is:

```bash
cd ~/underparameterized_rep_learning
unset PYTHONHOME PYTHONPATH
export REP_STORAGE=/mnt/t7shield/dz2478/rep-learning
export TMPDIR=/tmp
export TORCH_HOME="$REP_STORAGE/torch-cache"
export MPLCONFIGDIR="$REP_STORAGE/matplotlib-cache"
mkdir -p "$TORCH_HOME" "$MPLCONFIGDIR"
set -o pipefail

/home/dz2478/miniconda3/envs/fedrep/bin/python -u run_all_models.py \
  --public-results embedding-runs/public \
  --dinov3-results "$REP_STORAGE/dinov3-results" \
  --target-results "$REP_STORAGE/target-vit-results-v2" \
  --dinov3-repo external/dinov3 \
  --dinov3-checkpoint checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --output "$REP_STORAGE/all-model-comparison" \
  --cache "$REP_STORAGE/all-model-cache" \
  --device cuda --workers 0 \
  --data-fraction 0.50 --epochs 100 --rounds 500 \
  --init-seeds 0 1 2 --timing-rounds 10 --timing-warmup 2 \
  --resume \
  2>&1 | tee -a "$REP_STORAGE/all-model-comparison.log"
```

Detach with Ctrl+A then D. Reattach with screen -r all-model-comparison.
The absolute Python path avoids accidentally using test_env. /tmp is on a Linux
filesystem; do not point it to the exFAT drive. The new environment is not copied
or installed. Large new checkpoints, caches and analysis outputs go to the external
drive. The original source results and their embedding caches must be retained.

Defaults are the 17 dimensions
2,4,6,8,10,16,24,32,40,48,56,64,96,128,192,256,384,
30 CIFAR clients (Dirichlet alpha=.3), 1000 FEMNIST writers, and data seed 0.
Encoder training is 100 epochs; downstream fitting is 500 rounds per ridge
candidate, with validation checkpoint selection. A resumed encoder starts at
the last completed epoch; an interrupted downstream dimension restarts.

To train all federated sweeps afresh instead of reusing previous DINOv2/iBOT/
DINOv3 results, omit --public-results and --dinov3-results and choose a fresh
--output. The target encoder/sweep directory can be reused independently.
Use --dry-run to print commands without executing them. Supplied source
directories are still validated in dry-run mode.

## Meaning of the single-client setting

Keep the original client partitions and frozen encoder. Concatenate ALL original
client training arrays to learn one basis and one classifier, with no personalized
heads. Validation and final test accuracy are evaluated on each original client's
validation/test arrays and averaged equally across clients. This preserves the
same evaluation weighting used for federated accuracy. Setting --clients 1 is not
equivalent and is not used: it could select just one FEMNIST writer.

The target encoder is pretrained once per dataset and shared across both
scenarios, all k, and downstream initialization seeds. The encoder pretraining
classifier is discarded before linear adaptation.

## Meaning of time and communication

Time is a synchronized replay of 2 warmup plus 10 measured alternating rounds
from each selected saved basis and ridge, on the same hardware/environment.
It includes head solves, client gradient computations, transfers of sufficient
statistics to the device, averaging client gradients, and QR retraction.
It excludes encoder training, embedding extraction, initialization, construction
of sufficient statistics, validation/test scoring, and network latency.
This is actual measured computation of the update operations; it is not the
wall time of the original complete training run. All k use the same operations.
The original accuracy sweeps use direct ridge fitting at k=d=384; the timing
panel replays alternating updates there too, explicitly avoiding a comparison
between a direct-fit shortcut and iterative updates. Do not describe that time
as the duration of the original k=384 training run.

Client computations are simulated sequentially/in chunks on one machine;
timing is not distributed wall-clock latency on parallel devices.
Measurements can be affected by other jobs on the GPU.

Communication is modeled as one d-by-k basis download plus one d-by-k gradient
upload per participating client per round: 2*n*d*k*bytes_per_scalar.
The default is 8 bytes (the float64 update implementation); --payload-bytes 4
models float32 payloads but does not change computation dtype. No optimizer,
protocol or encryption overhead is included. Personalized heads stay local.
The pooled scenario has zero communication. This model is meaningful for
decentralized full participation even though this code simulates clients centrally.

Original cached embeddings are reused using their recorded encoder identity.
This supports timing old DINOv2/iBOT runs under the new Python/PyTorch environment
without silently changing features. If the original caches are absent and the
encoder environment differs, the script fails rather than silently substituting
new embeddings.

## Saved outputs and restyling

all-model-comparison/experiments.json points to every source sweep.
New pooled sweeps are under sweeps/. Each contains config.json, metrics.csv,
partition and preprocessing files, plus model_DATASEED_INITSEED_K.npz holding
the selected basis and effective classifier weights. These are saved at every
requested dimension/seed, not every optimizer round.

The target-ViT source contains each dataset's best.pt, last.pt (optimizer,
scheduler and RNG state), config.json, partition.json and history.json.
It keeps best and latest encoder checkpoints, not a checkpoint for every epoch.
Pretrained public backbone weights remain in their checkpoint/cache locations.
Keep all source folders: the suite references existing models without copying
them. No source checkpoints are deleted.

analysis/three_panel_metrics.csv saves accuracy, timing, modeled payload and
source hashes. analysis/round_samples/*.npy saves every measured round duration.
analysis/timing_config.json records hardware and settings. Timing resumes point
by point and checks that source metrics/checkpoints have not changed.

The four figures are:

- analysis/figures/dinov2_three_panels.png and .pdf
- analysis/figures/ibot_three_panels.png and .pdf
- analysis/figures/dinov3_three_panels.png and .pdf
- analysis/figures/target-vit_three_panels.png and .pdf

To regenerate figures after changing styles, without training, embedding, or
benchmarking:

```bash
/home/dz2478/miniconda3/envs/fedrep/bin/python plot_all_models.py \
  --suite /mnt/t7shield/dz2478/rep-learning/all-model-comparison \
  --plot-only
```

Pointwise interval values are also saved in figures/confidence_intervals.csv.
Timing uses the same device for all sources. To change timing settings/hardware,
choose a new suite output; do not mix timings from different machines.

Validation: small synthetic CIFAR and FEMNIST CPU runs tested pooled scoring
against the original client partitions, model writes, sweep resume, measured
update replay including k=384, zero pooled payload, timing resume and plot-only
rendering. Server-scale runs and CUDA timings remain to be established on the
server.
