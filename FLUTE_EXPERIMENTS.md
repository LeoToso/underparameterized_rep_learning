# FLUTE and nonlinear representation experiments

These experiments extend the saved **federated** encoder suite. No single-client
or pooled comparison is used. Accuracy is the unweighted mean of the original
clients' held-out accuracies, with the same client partitions and preprocessing.
The existing reference method is reused, not retrained or replaced.

Sources: [FLUTE paper](https://arxiv.org/pdf/2406.04596), Algorithms 1 and 2,
Eqs. (5)-(6) and (49)-(51); [authors' implementation](https://github.com/RenpuLiu/flute).
The split cross-moment initializer follows Section 3, Eqs. (2)-(3), of
`Underparameterized_representations (19).pdf`. Implementations here were written
from the equations; they are adapters for this repository's frozen features,
not a reproduction of the authors' original CNN training pipeline.

## Installation and launch on the accelerator

Use the existing environment at
`/home/dz2478/miniconda3/envs/fedrep/bin/python`. Do not install a conda environment
on the exFAT external drive. Code, checkpoints, and results can live there;
temporary files use `/tmp`. If the home disk is full, extract a GitHub source
archive onto the external drive instead of running `git pull`.

From the extracted repository directory:

```bash
export REP_STORAGE=/mnt/t7shield/dz2478/rep-learning
screen -S flute-experiments
bash run_flute_extensions.sh example1
bash run_flute_extensions.sh pilot
```

Detach with Ctrl-A, then D. Reattach with `screen -r flute-experiments`.
The pilot uses DINOv2 FEMNIST, k=32,64, seed 0, and 50 rounds. It checks runtime,
stability, validation histories, and the data path. The saved reference has its
original full training budget, so **pilot accuracy is not a final comparison**.

After reviewing the pilot, the full experiment commands are:

```bash
bash run_flute_extensions.sh encoders
bash run_flute_extensions.sh nonlinear
```

Each command is independently resumable by repeating the same command. Run them
sequentially on one GPU. Default full settings inherit the source k grid, seeds,
data seeds, and round budget (currently 17 dimensions, 3 initialization seeds,
500 rounds). Each new method tunes a validation-only learning-rate grid;
MSE controls also tune the source ridge grid. This is substantially more work
than the pilot. Extra Python options can be appended. Changed options require
a new output root, e.g. `REP_EXTENSION_OUTPUT="$REP_STORAGE/flute-v2" bash ...`.
`REP_SUITE` and `REP_PYTHON` override the source suite and interpreter.

Results appear under `$REP_STORAGE/flute-experiments/`:

- `example1/`: initialization and trajectory CSVs, transmitted messages,
  task coefficients, PNG/PDF figure.
- `pilot/`, `encoders/`, `nonlinear-femnist/`: metrics, per-trial validation
  histories, selected `best.pt`, resumable `last.pt`, payloads and timings.
- Each completed encoder run has a `figures/` directory with PNG/PDF plots
  and `confidence_intervals.csv`. Accuracy plots use logarithmic k axes.

Replot completed encoder results without retraining:

```bash
PYTHON=/home/dz2478/miniconda3/envs/fedrep/bin/python
"$PYTHON" plot_encoder_extensions.py --results "$REP_STORAGE/flute-experiments/encoders"
"$PYTHON" plot_encoder_extensions.py --results "$REP_STORAGE/flute-experiments/nonlinear-femnist"
```

## Example 1: what is being tested

FLUTE Example 1 constructs orthogonal client directions with distinct strengths.
Locally optimal factors can be scaled so their representation average is the
average of all client directions, rather than the strongest direction. This is
an **aggregation counterexample**; it does not establish that randomly initialized
FedRep always fails. The plot labels this baseline `Local representation average`.

`run_flute_example1.py` compares random initialization, classical y-squared
second moments, and the report's split cross-moments. For each client, two
independent halves produce averages of y*x; the server symmetrizes their outer
product and takes the largest algebraic eigenvector. An odd final observation
is discarded. For isotropic Gaussian covariates, the population split estimator
is the task covariance, so its top eigendirection avoids the aggregation issue.
The empirical estimator can be indefinite; singular vectors would be incorrect.
It communicates two d-vectors per client instead of a d-by-d moment matrix.

The left panel varies finite initialization samples and reports subspace error.
The middle panel uses **population updates** after initialization at the largest
sample budget: exact local heads plus QR gradient updates for our method, and
Algorithm 1 for FLUTE. The bad average is held fixed as an aggregation baseline.
This separates initialization quality from subsequent finite-sample noise; it
is not a test of the report's fresh-batch finite-sample theorem. Raw CSVs include
the report's initialization-basin diagnostic. Finite-sample recovery is measured,
not assumed. Plotting clips only the displayed subspace intervals to [0,1] and
uses a 1e-16 risk floor on the logarithmic axis.

## Encoder FLUTE comparisons

- `flute-linear`: Algorithm 1 with multi-output one-hot squared loss, old-state
  server regularizer gradients, gamma1=1/4 and gamma2=1/8, and no QR. The paper's
  scalar task setting is extended to classification. To keep the task-spectrum
  scale stable as client count changes, training targets are y/sqrt(M), and
  effective output heads are sqrt(M)*W. This scaling is an explicit adaptation.
- `flute-general`: Algorithm 2 classification loss, local feature/head penalties,
  and the unsquared, normalized, training-class-masked neural-collapse penalty.
  The shared representation is linear on the frozen embeddings. All clients
  participate, local updates use full batches, and shared parameters are averaged.
  The server updates heads with the paper's **sum** of NC penalties; the authors'
  code averages this penalty instead. Defaults: local feature/head/NC weights
  0.0005/0.0025/0.25, server head step 0.5, one local step per round. The local
  learning rate is validation tuned.

Both use the original data seeds, client IDs, preprocessing, and held-out splits.
Training fails explicitly if partitions/preprocessing differ. All validation
selection uses macro client accuracy; test data is evaluated only after selection.
Nonfinite trials are recorded. Inspect histories and selected rounds: a finite
round-zero checkpoint can still be selected if training does not improve it.

These real-data multiclass experiments are outside the report's isotropic
Gaussian scalar regression assumptions. More clients need not improve every
writer's classification accuracy, even if a statistical error bound improves.

## FEMNIST nonlinear controls

The primary diagnostic compares two shared representations:

```text
deep-linear-mse: z -> Linear(d,384) -> identity -> Linear(384,k) -> local ridge head
nonlinear-mse:   z -> Linear(d,384) -> GELU     -> Linear(384,k) -> local ridge head
```

They have equal parameter counts, identical initial representation tensors for
each seed, the same head solver/loss, and the same validation search. All logits
pass through k; no classifier bypasses the bottleneck. Shared updates use Adam
on the equally weighted client MSE. Local ridge heads are solved exactly.
The original shallow linear method is also plotted. The deep linear control
separates an activation effect from changing parameterization or parameter count.
The default hidden width 384 covers the full source k grid. Reducing `--hidden`
below k introduces an additional rank limit for the deep linear control.

Optional `deep-linear-ce` and `nonlinear-ce` controls use cross-entropy and local
SGD heads (`--head-steps 5 --head-lr .1`). Run these together in a separate output
to distinguish loss changes from nonlinearity, for example:

```bash
REP_EXTENSION_OUTPUT="$REP_STORAGE/flute-ce-controls" \
  bash run_flute_extensions.sh nonlinear --methods deep-linear-ce nonlinear-ce
```

An improvement of nonlinear over matched linear supports a limitation of the
linear adapter under this protocol. Similar results do not prove an intrinsic
encoder ceiling: optimization, head objective, data, or tuning can still limit it.
No FEMNIST improvement is claimed before the actual server experiments run.

## Timing, payload, uncertainty, and verification

Update timing excludes embedding extraction, validation, and hyperparameter
search. Saved selected models are replayed on the same machine; the original
method's updates are also rebenchmarked there. These are update costs, not total
training time. The original k=384 accuracy uses its direct-ridge shortcut;
its plotted update time still replays an alternating update, as in existing plots.
Payload counts numerical parameter bytes: linear FLUTE includes shared basis
and head upload/download (float64); General FLUTE includes basis/head exchange
and bias upload (float32); nonlinear controls communicate shared parameters
only (float32). Transport headers are excluded. Costs reflect these precision
and architecture differences rather than assuming identical messages.

The plots report client-average test accuracy per run, then means and Student-t
95% intervals over initialization seeds (nested averaging over data seeds),
not confidence intervals over individual writers. Displayed accuracy bands stay
within [0,100]; raw intervals are retained in CSV.

Local verification:

```bash
python -m unittest discover -s tests -p test_flute_extensions.py
python tests/smoke_extensions.py
```

The tests check paper-gradient agreement, exact population moments, independent
split messages, General FLUTE's NC server update, matched bottlenecks, all six
methods, checkpoint resume, and plotting. The smoke test uses generated cached
features and tiny fixtures; it is not a benchmark result.
