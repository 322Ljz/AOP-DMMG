# AOP-DMMG

AOP-DMMG is a dual-branch deep learning model for antioxidant peptide (AOP) prediction. It combines a peptide sequence branch with a residue-level graph branch and integrates their representations through a dual-modulated gated fusion module.

This repository provides source code, example configuration, prepared FASTA datasets, and pretrained five-fold models for independent testing.

## Repository Layout

```text
AOP-DMMG/
|-- configs/
|   `-- config.yaml
|-- data/
|   |-- Total-train.fasta
|   |-- Total-test.fasta
|   `-- Total-test-2023.fasta
|-- model/
|   |-- best_model_fold1.pth
|   |-- best_model_fold2.pth
|   |-- best_model_fold3.pth
|   |-- best_model_fold4.pth
|   `-- best_model_fold5.pth
|-- src/
|   |-- atom_feature.py
|   |-- dataset.py
|   |-- metrics.py
|   |-- model.py
|   |-- prepare_data.py
|   `-- train_utils.py
|-- train.py
|-- test.py
|-- requirements.txt
|-- README.md
```

## Installation

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
```

RDKit is required for residue-level graph construction. If RDKit cannot be installed through pip on your platform, install it with Conda first:

```bash
conda install -c conda-forge rdkit
```

## Data Format

Input files are labeled FASTA files. Each FASTA header should contain a binary label (`0` or `1`) or positive/negative text.

```text
>peptide_001|1
ACDEFGHIK
>peptide_002|0
GGGPPAA
```

Default data paths are defined in `configs/config.yaml`:

- `data/Total-train.fasta`
- `data/Total-test.fasta`
- `data/Total-test-2023.fasta`

## Independent Testing With Pretrained Models

By default, `test.py` uses the pretrained fold models in `model/`.

```bash
cd code_iter/AOP-DMMG
python test.py --config configs/config.yaml
```

Prediction files and metric summaries are written to:

```text
outputs/predictions/
```

The script prints ensemble test metrics and the first few prediction rows to the console. It does not save train/test log files.

## Testing Your Own Trained Checkpoints

After training, use your own checkpoints under `outputs/checkpoints/`:

```bash
cd code_iter/AOP-DMMG
python test.py --config configs/config.yaml --checkpoint_dir outputs/checkpoints
```

The checkpoint directory should contain:

```text
best_model_fold1.pth
best_model_fold2.pth
best_model_fold3.pth
best_model_fold4.pth
best_model_fold5.pth
```

## Training

Run five-fold cross-validation training:

```bash
cd code_iter/AOP-DMMG
python train.py --config configs/config.yaml
```

Best fold checkpoints are written to:

```text
outputs/checkpoints/
```

The training script prints progress, best validation metrics for each fold, and the cross-validation mean/std summary to the console only. It does not save separate log files.

## Main Configuration

Important fields in `configs/config.yaml`:

- `paths.train_fasta`: training FASTA path
- `paths.test1_fasta`: first independent test FASTA path
- `paths.test2_fasta`: second independent test FASTA path
- `paths.pretrained_model_dir`: pretrained model directory, default `model`
- `paths.checkpoint_dir`: training checkpoint output directory, default `outputs/checkpoints`
- `paths.prediction_dir`: prediction output directory, default `outputs/predictions`
- `testing.ensemble`: whether to average predictions from all five fold models

## Notes

- CUDA is used automatically when available and `project.device` is set to `auto`.
- Runtime outputs under `outputs/` are ignored by Git.
- Pretrained models under `model/` and FASTA files under `data/` are kept as part of this release.
