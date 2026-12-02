[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-green.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.02.24.707713-b31b1b?logo=biorxiv&logoColor=white&labelColor=gray)](https://www.biorxiv.org/content/10.64898/2026.02.24.707713)

# Domain Adaptation Benchmark Results

This repository contains the code to reproduce the results of the benchmark paper

M. Bohl, M. Esteban-Medina, N. Beerenwinkel, and K. Lenhof, [*Domain-adaptation deep learning models do not outperform simple baseline models in single-cell anti-cancer drug sensitivity prediction*](https://www.biorxiv.org/content/10.64898/2026.02.24.707713v1), [**bioRxiv**](https://www.biorxiv.org/content/10.64898/2026.02.24.707713v1) (2026).


## Setup

To reproduce the results, you need to have conda installed.
You can create the conda environment with the following command:

```bash
conda env create -f environment.yaml
```

This will create a conda environment named `benchmark` with all the necessary packages (~10 minutes installation time on normal desktop PCs).

PRECISE is installed from `NKI-CCB/PRECISE` with `--no-deps`, so the unrelated PyPI package named `precise` is not used and the benchmark environment keeps its pinned numpy/pandas/scikit-learn versions:

```bash
pip install --no-deps "git+https://github.com/NKI-CCB/PRECISE.git@f1b1399b85a229e65b2fb33a48d97c8b0ee4eec6"
```
Additionally, you need a Weights & Biases (wandb) account. The section below explains a minimal configuration needed to run the `code/hyper_tuning.py` and `code/independent_evaluation.py` scripts.

Furthermore, this repository only contains a small subset of one dataset for demonstration purposes. For replicating the results, you need to download and unzip the datasets used in the benchmark paper from [Zenodo](https://zenodo.org/records/23480013) into `datasets/processed/`.

### Weights & Biases Setup
- The hyperparameter tuning script logs the results to Weights & Biases (wandb). 
- Create or use an existing wandb account at https://wandb.ai and copy your API key (Profile → Settings → API Keys).
- Activate the `benchmark` environment and authenticate by running `wandb login <your_api_key>` (or set `WANDB_API_KEY=<your_api_key>` in the shell before starting the script).
- After authentication, `code/hyper_tuning.py` will create a run group per drug/target/model and store the local cache under `code/wandb/` automatically, no further setup is required.

## Hyperparameter Tuning

To reproduce the hyperparameter tuning, you can run the `hyper_tuning.py` script.
The script takes the following arguments:
- `--drugs`: A list of drugs to process.
- `--n_trials`: The number of Optuna trials.
- `--model`: The name of the model to tune.

For example, to run the hyperparameter tuning for the scDEAL model on the drug SN-38 with 10 hyperparameter combinations (Optuna trials), you can run the following command:

```bash
bash -c "conda activate benchmark && python code/hyper_tuning.py --drugs SN-38 --n_trials 10 --model scDEAL"
```

On a CPU-only desktop PC, this 10-trial run wil take approximately 80 minutes. Note that only baseline models (logistic regression, catboost, PRECISE) and scDEAL will run with the demo dataset. scATD, SCAD, and SSDA4Drug require the full datasets to run due to their batch sizes.

## Directory Structure

- `code/`: Contains the source code for the models and experiments.
- `datasets/`: Contains the datasets used in the paper.

## Code Overview

The `code/` folder gathers data processing helpers, experiment orchestration scripts, and the individual implementation of each transfer learning framework.

- `code/data_utils.py`: Shared data processing helpers for the harmonization of datasets, gene vocabularies (including scATD-specific alignment), etc. Also builds PyTorch dataloaders such as `CombinedDataLoader` for paired source/target batches and `create_shot_dataloaders` for semi-supervised setups.
- `code/training_utils.py`: Shared training helpers and baselines. It sets global seeds, defines callbacks (e.g., delayed early stopping), computes model metrics, and wraps framework-specific runners (`run_scad_benchmark`, `run_scdeal_benchmark`, etc.) alongside classical baselines such as CatBoost and logistic regression.
- `code/hyper_tuning.py`: Runs Optuna sweeps per drug/domain and logs trials to Weights & Biases. It standardizes preprocessing, constructs framework argument objects, and dispatches to the runners above.
- `code/independent_evaluation.py`: Repeats the preprocessing pipeline for held-out target datasets and launches framework benchmarks/few-shot baselines with consistent defaults, enabling cross-dataset comparisons.
- `PRECISE`: Classical source-to-target domain adaptation baseline installed from `NKI-CCB/PRECISE`; tuning keeps `n_factors=70` and `n_pv=40` fixed, searches `method` over `consensus` and `elasticnet`, searches `n_representations` over 50, 100, and 150, and tunes `l1_ratio` only for `elasticnet`.
- `code/frameworks/`: Houses the Lightning implementations of each domain adaptation method:
  - `SCAD/`: Domain-adversarial Lightning module that couples a shared encoder, response predictor, and gradient-reversal discriminator with a tunable weight lambda.
  - `scATD/`: Wraps a pre-trained Dist-VAE encoder and classifier head. `setup` loads checkpoints, aligning gene vocabularies by padding/truncation; fine-tuning alternates between frozen-classifier warm-up and optional encoder unfreezing, optimizing cross-entropy plus an RBF MMD penalty via manual optimization.
  - `scDeal/`: Implements the three-stage scDEAL workflow. Autoencoder/predictor pretraining is followed by a DaNN domain adaptation step with BCE, MMD, and Louvain-cluster similarity regularizers, orchestrated through manual optimization. Utilities in `scDEAL_utils.py` construct target KNN graphs and Louvain assignments.
  - `SSDA4Drug/`: Lightning module that implements SSDA4Drug with a shared encoder and classifier to which adversarial perturbations can be applied optionally. Training mixes supervised cross-entropy (source + few-shot target) with alternating entropy minimization and maximization on unlabeled target batches, implemented directly in the Lightning module.

## Adding a New Benchmark Method

See [`code/adding_a_new_model.ipynb`](code/adding_a_new_model.ipynb) for a walkthrough with code snippets, using PRECISE as the example. In short:

0. Make the method importable: install it as a package (like PRECISE, see [Setup](#setup)) or add a folder under `code/frameworks/<YourMethod>/`.
1. Understand the runner's inputs and outputs: `prepare_data` preprocesses the data identically for every method, and each runner returns the same metrics dictionary.
2. Write `run_<yourmethod>_benchmark(...)` in `code/training_utils.py`, following the existing runners.
3. Register the method in `code/hyper_tuning.py`: import the runner, add a `<YourMethod>Args` class, a search-space branch in `objective`, and `initial_params`.
4. Smoke-test: `WANDB_MODE=offline python code/hyper_tuning.py --drugs SN-38 --n_trials 2 --model <YourMethod>`

## Downloading Data
- To reproduce the results, you will need to download and unzip the processed datasets used in the paper into  `datasets/processed/`. The datasets can be downloaded from [Zenodo](https://zenodo.org/records/23480013).
- To run scATD, the pre-trained model weights (file checkpoint_fold1_epoch_30.pth) need to be downloaded from figshare (https://figshare.com/articles/software/scATD/27908847) and placed in `code/frameworks/scATD/pretrained_models/`.
- If the original URL of the pretrained scATD model doesn't work, we provide a copy of the model weights in the repository on [Zenodo](https://zenodo.org/records/23480013).

    

## License

This repository is released under the MIT License (see `LICENSE`). Some files under `code/frameworks/scDeal/` and `code/frameworks/scATD/` are adapted from scDEAL (and the projects it builds on) and from scATD, and stay under their original licenses; see `THIRD_PARTY_NOTICES.md` and `third_party/`.
