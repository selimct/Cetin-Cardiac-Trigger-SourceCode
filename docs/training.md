<!--
# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.de>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).
-->

# Train your own model

The standard workflow is:

```text
Recordings → raw-rate parquet → reviewed R-peak annotations
           → patient-wise LOPO training and evaluation → deployment
```

The model learns to detect R-peaks from ECG and, by default, pulse input.
Training applies the causal preprocessing used for live prediction, converting
400 Hz raw samples into delayed 100 Hz model features. Supply raw-rate recordings; the
training script builds the features and model windows. Use
[`run/train_lopo.py`](../run/train_lopo.py) for nested leave-one-patient-out
(LOPO) training and evaluation.

Run commands from the repository root. Examples use `my_model` as a new model
name and illustrative patient paths. Script documentation and `--help` describe
additional settings.

Training report plots default **off on Jetson** and **on elsewhere**. Detection
uses `/etc/nv_tegra_release` or a Jetson device-tree model name, so ARM
workstations retain plotting by default. Use `--plots` or `--no-plots` to
override this in training, fine-tuning, LOPO and HPO commands. JSON configs
accept `"plots": true`, `false`, or `null`; null keeps automatic host detection
when moving a config between machines. The resolved value is logged and saved
as `plots_enabled`.

With plots disabled, checkpoint/threshold selection, event parquet files,
threshold-search CSV and numerical JSON reports are still produced. Plotting
does not import `matplotlib` or `mplhep` in this mode. Enabling plots requires
the plotting dependencies from the training extras. For example:

```bash
/home/orin/envs/jet/bin/python run/train.py --help  # lists --plots / --no-plots
```

New training defaults to a single delayed 100 Hz primary output: four raw
samples per frame, a 100-frame one-second window, and one subsequent frame of
context. The default holdoff is 400 ms (`min_distance=40`). Saved configurations
retain their declared timing, architecture, and explicit holdoff settings.

The recipe wrapper trains and publishes the five delayed model families:

```bash
./train_models_lopo.sh --dry-run
./train_models_lopo.sh --parallel 2 --start-delay-minutes 0
```

`delayed-100hz` remains an alias for the default. Use `normal` to explicitly
train 50 Hz current-frame models (`min_distance=20` for the same 400 ms holdoff):

```bash
./train_models_lopo.sh normal --only ecg3 --dry-run
```

To train ECG3 without pulse input at 100 Hz:

```bash
./train_models_lopo.sh delayed-100hz --only ecg3 --nopuls
```

`--nopuls` overrides the recipe's `not_use_puls` setting without editing it.
The run is named `ecg3_nopuls_delayed_100hz`, with training outputs under
`models/ecg3_nopuls_delayed_100hz_cv/nested_lopo/`, published artifacts under
`finished_models/ecg3_nopuls/delayed_100hz/`, and a separate metrics overview at
`models/lopo_nopuls_delayed_100hz_metrics_overview.txt`. The flag also works
with the wrapper's `normal` and joint `recovery` modes.

To train at 100 Hz using only ECG1 and ECG2 (no ECG3 or pulse input):

```bash
./train_models_lopo.sh delayed-100hz --only ecg12 --nopuls
```

This selects the optional `ecg12` recipe and publishes
`ecg12_nopuls_delayed_100hz` under `finished_models/ecg12_nopuls/delayed_100hz/`.
Training outputs go under `models/ecg12_nopuls_delayed_100hz_cv/nested_lopo/`.
The window defaults to one second. Add `--window-size 600` for six seconds
and the separate name `ecg12_nopuls_ws600_delayed_100hz`.

Direct Python training defaults to delayed 100 Hz too. Select
`--prediction-mode current` for fresh 50 Hz training, or explicitly provide an
existing 50 Hz configuration. See the [100 Hz guide](100hz-delayed-target.md)
for targets, physical histories, publication paths, and the frame-tier metric
policy. Use new model names when changing an existing model's target contract.

To train ECG3 at 100 Hz with a six-second sliding window (600 frames):

```bash
./train_models_lopo.sh delayed-100hz --only ecg3 --window-size 600
```

This uses the recipe's 400 ms holdoff (`min_distance=40`) and includes pulse
input. Add `--nopuls` to disable pulse input. Results are written under
`models/ecg3_ws600_delayed_100hz_cv/nested_lopo/` and published under
`finished_models/ecg3_ws600/delayed_100hz/`. The window override uses frames at
the selected model rate and takes precedence over the recipe's window size.
An explicit `--window-size N` adds `_wsN` before the mode suffix; combined with
`--nopuls`, the name is `ecg3_nopuls_ws600_delayed_100hz`. Metrics summaries
also include the window suffix. Omitting the option keeps the existing names.

Recovery is excluded by default. Joint recovery requires
`./train_models_lopo.sh recovery` (or `--recovery-head`); frozen recovery scripts
require `--recovery-models`. The Python training entrypoints also require an
explicit `--recovery-models`, `--recovery-head`, or `--recovery-only` when a source
configuration enables recovery. See [recovery training](recovery-head.md).
The wrapper's learning rate, seed, and epoch budget remain defined by its options
and the recipes in `config/lopo_recipes/`.

Preprocessing is versioned separately through `preprocessing_contract_version`,
currently **4**. The Python extension and native runtime share the same version
constant. New training configurations, preprocessing caches, and deployment
manifests record version 4. Training rejects version 3 caches; regenerate them
from raw recordings. Inference and deployment also support saved contract-3
current-frame models at 400 Hz with eight-sample frames and default quality
histories (10/200 frames), preserving their original version metadata. Contract 3
cannot describe delayed/four-sample models or new quality horizons. Existing
configs can also supply settings for fresh training. See the
[Jetson deployment guide](jetson-model-deployment.md). Rebuild both
native components after updating:

```bash
bash run/rebuild_native.sh --python-extension
```

This contract bump does not change the numerical feature transformations.
Metrics and threshold-policy versions remain separate.

## Workstation setup

Use Python 3.10 or 3.11 and a C++ build toolchain. From a fresh checkout:

```bash
bash setup.sh --profile workstation
```

This creates or reuses `.venv`, installs the training/export dependencies, and
builds the shared native processing code. Development tests are not bundled.
Use `.venv/bin/python`
for subsequent Python commands. A workstation build can run without TensorRT;
the deployment engine is built on the Jetson.

## Use the annotated dataset

This distribution includes 45 annotated Parquet recordings under `data/live/`,
grouped by patient, for example `data/live/p01/p01_out.parquet`.
These files are ready for
[patient grouping](#group-recordings-by-patient) and training. The next section
covers preparing additional recordings yourself.

## Prepare your own recordings

For paired scanner/PMU logs, put each recording's `.ecg` and `.puls` files
together under `data/raw/<patient>/`. Convert one recording with:

```bash
.venv/bin/python run/prep_read_log_to_parquet.py data/raw/p01/session.ecg
```

This writes `data/raw/p01/session.parquet` with synchronized signals and
source offsets removed. The converter creates a placeholder `target` column;
it does not provide reviewed R-peak labels. For UART recordings, use the
[capture converter](hardware.md#record-input-for-troubleshooting) instead.

Create an initial annotation proposal:

```bash
.venv/bin/python run/prep_window_annotate.py data/raw/p01/session.parquet \
    --ecg-col ecg1_raw
```

The explicit ECG column lets this example use the converter output directly.
Choose an ECG lead and annotation settings appropriate for the recording. The
tool uses pulse timing to propose R-peaks and writes
`data/flagged/p01/session.parquet`.

Inspect and correct the proposed labels before training. In `target`, a value
of 1 marks an R-peak sample and 0 marks other samples. Automatically proposed
labels and scanner trigger markers are not a substitute for reviewed ground
truth. Keep the original recordings so corrections remain traceable.

For the standard configuration, prepared files contain:

| Column | Meaning |
| --- | --- |
| `time_ms` | Sample time in milliseconds. |
| `ecg1_raw`, `ecg2_raw`, `ecg3_raw` | Raw-rate ECG channels after source calibration. |
| `puls_raw` | Raw-rate pulse signal after source calibration. |
| `target` | Reviewed binary R-peak labels. |
| `raw_idx` | Sample index, preserving recording continuity. |

The supplied PMU and UART converters derive `ecg3_raw` as ECG2 minus ECG1.
The current default training configuration uses all three ECG columns. Other
channel choices are configured in the training script. Do not supply
pre-normalized features or subtract source offsets a second time.

Keep separate recordings identifiable. Discontinuous sample indices and sequence
boundaries reset preprocessing; joining unrelated recordings into one continuous
stream would carry signal history across that boundary.

## Group recordings by patient

Use the dataset's existing layout, with one directory per patient directly
under `data/live/`. For example:

```text
data/live/
├── p01/
│   ├── p01_out.parquet
│   ├── p01_head.parquet
│   └── p01_head_gradient.parquet
├── p05/
│   └── p05_out.parquet
└── p06/
    └── p06_out.parquet
```

This shows only a few example recordings. Each patient directory can contain
multiple parquet files. Add your own reviewed recordings using the same layout,
keeping every recording from the same person together, including repeat
sessions. The script includes all parquet-containing patient directories under
the selected root, requires at least three patients, and creates the training,
validation, and test splits itself.

## Train with leave-one-patient-out evaluation

Choose a new model name so an earlier run's artifacts are kept separately:

```bash
.venv/bin/python run/train_lopo.py \
    --modelname my_model \
    --patient-root data/live
```

For each outer fold, the script holds out one patient for testing. Inner folds
use the remaining patients to select the training duration and detection
threshold. The held-out test patient does not participate in that selection.
Every patient takes a turn as the outer test patient.

After evaluating the folds, the script selects a training duration and threshold
from the inner-fold results and trains a final deployment model on all supplied
patients. Nested LOPO trains many models, so expect it to take longer than a
single training run.

With the example name, results are written to
`models/my_model_cv/nested_lopo/`. The saved model name is `my_model_cv`:

| Output | Use |
| --- | --- |
| `best.pth` | Final deployment model trained on all supplied patients. |
| `train_config.json` | Matching model, preprocessing, and selected threshold settings. |
| `summary.json` | Overall held-out evaluation and final model information. |
| `outer_results.csv` | Held-out results for each test patient. |
| `outer/` | Individual fold checkpoints, predictions, and evaluation artifacts. |
| `patient_frames.parquet` | Cached patient features, saved by default for reuse. |

Keep `best.pth` and `train_config.json` together. A checkpoint alone does not
describe how input signals must be processed. Rebuild cached features after
changing recordings or preprocessing settings.

## Evaluate before deployment

Start with `summary.json` and `outer_results.csv`. These report performance on
patients held out during the outer folds. Inspect individual patients' results
under `outer/` to understand where detection succeeds or fails.

Review missed beats, extra triggers, and timing errors alongside the signal
traces. Sensitivity describes how many reference beats were detected; positive
predictive value describes how many detections were correct. Event timing and
physical output delay also matter for triggering, so inspect those separately
from detection counts.

Model preparation checks agreement between PyTorch, ONNX, and TensorRT. That
agreement does not replace evaluation on held-out recordings or measurement of
the deployed system's physical timing.

The final `best.pth` has seen all supplied patients. Running it on those same
recordings is useful for inspection, but its results are not held-out test
performance. For additional independent evaluation, use new patients with the
[offline prediction command](README.md#use-a-model-on-a-recording) and
[metrics guide](metrics.md).

## Deploy the result

Follow [Prepare and deploy a model](README.md#prepare-and-deploy-a-model) using
model name `my_model_cv` and source directory
`models/my_model_cv/nested_lopo/`. Deploy its final `best.pth` with the matching
`train_config.json`. Routine live threshold adjustments are covered in
[the operation guide](README.md#adjust-the-detection-threshold).

## Export model settings for a paper

Create an editable Word table from a saved configuration:

```bash
.venv/bin/python run/create_model_table.py \
  --config finished_models/base/delayed_100hz/train_config.json
```

The report is written to `dbg/ecg3_delayed_100hz/ecg3_delayed_100hz_parameters.docx`.
You can also pass a model directory or use `--modelname` to find an unambiguous config in
`finished_models/` or `models/` (including nested LOPO directories). With an
explicit config, `--modelname` overrides the report's output directory name.

Pass multiple model directories, names, or config paths to create **one Word
document** with each model's table starting on a new page:

```bash
.venv/bin/python run/create_model_table.py \
  finished_models/base/delayed_100hz finished_models/slope/delayed_100hz \
  --modelname paper_models
```

This writes `dbg/model_tables/paper_models_parameters.docx`. Input order is
preserved. Captions are numbered `Table S1`, `Table S2`, etc., restarting at 1
in each document. Each caption reads “Model architecture and training parameters
for the <modelname> model.” You may also repeat `--config` for multiple JSON files. Use explicit
paths if a short model name matches more than one saved configuration.

The compact two-column table groups the main architecture, input/preprocessing,
training, validation, and detection settings into about 15 rows. Inactive features
and implementation details are omitted. Missing settings use the shared
`TRAINING_DEFAULTS` and are marked with an asterisk. These current defaults
cannot establish historical settings that were not saved.

Single-model reports are named `dbg/<modelname>/<modelname>_parameters.docx`. Configs and
model artifacts are only read; the script writes exclusively under `dbg/` and
does not start training or require additional Word libraries.

The report uses a saved `gradient_updates_final_fit` count when available.
For LOPO models without a saved count, the report looks for the saved
`models/<modelname>_cv/<cv_method>/patient_frames.parquet` cache (or its recorded
location). It reads only patient, sequence, frame-index, and recording identifiers.
The final-fit update count uses valid windows within each sequence, rounds batches
up per epoch, and multiplies by the selected epoch count. It excludes CV fits.
For delayed models, each window also requires contiguous frame indices.
The count is nominal: mixed-precision overflow skips are not recorded. If the
cache is absent, the row is omitted; no frames are regenerated.
