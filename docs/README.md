# Documentation Index

Complete documentation for the table-synthesizers project. For a quick overview, see the root [README.md](../README.md).

## Getting Started

| Document | Description |
|----------|-------------|
| [Root README](../README.md) | Project overview, installation, and quick start |
| [CLAUDE.md (root)](../CLAUDE.md) | Development guide and project constraints |
| [Development Guide](CLAUDE.md) | Detailed architecture, API reference, and contributing guide |

## Models and Tests

| Document | Description |
|----------|-------------|
| [Available Synthesizers](../README.md#available-synthesizers) | All models, with their parameters |
| [Model Status](MODEL_STATUS.md) | Test status and quality numbers of each model. CI writes this file. |
| [Model Status (JSON)](model_status.json) | The same status as data |
| [Testing](../README.md#testing) | Test stages, and the tests that CI runs |
| [Privacy-Preserving Synthesis](../README.md#privacy-preserving-synthesis) | Models with differential privacy |

## GPU, Docker and Configuration

| Document | Description |
|----------|-------------|
| [GPU Acceleration](../README.md#gpu-acceleration) | GPU speedup, and device and batch size helpers |
| [Docker Images](../README.md#docker-images) | The base, gpu and synthcity images, and their pinned package versions |
| [Config System](../config/README.md) | JSON configuration files and customization |
| [WandB Integration](../README.md#wandb-integration) | Weights & Biases logging. The options are in `src/stg/wandb_manager.py`. |

## Removed Guides

Commit 5d81629 (2026-02-21) removed 24 older guides from this folder, for example the GPU, WandB, POC and training guides. Some of their content is out of date. To read one of them, use `git show`:

```bash
git show 5d81629^:docs/GPU_ACCELERATION_GUIDE.md
```

## Quick Reference

### Available Models (16 total)

**GPU-Accelerated (10-50x speedup)**:
CTGAN, TVAE, TabDDPM, PATECTGAN, AutoDiff, GREAT, NFlow, TabSyn, LTM_VAE

**CPU-Only**:
Identity, CART, DPCART, SMOTE, AIM, BayesianNetwork, ARF

### Installation (4-Tier Requirements)

```bash
# Base only (Identity, CART, DPCART, SMOTE, AIM - no torch needed)
pip install -r requirements.txt

# GPU models on Blackwell (CTGAN, TVAE, TabDDPM, PATECTGAN, AutoDiff, TabSyn)
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-gpu.txt

# CPU torch models (same GPU models, running on CPU)
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt

# Synthcity models (BayesianNetwork, ARF, GREAT, NFlow - best on Python 3.11)
pip install -r requirements-synthcity.txt
```

| File | Provides | Key Packages |
|------|----------|-------------|
| `requirements.txt` | Base (CPU-only models) | pandas, numpy, sklearn, scipy |
| `requirements-gpu.txt` | GPU models (CUDA SM 12.1) | torch>=2.7, torchvision, transformers |
| `requirements-cpu.txt` | GPU models on CPU | torch>=2.7 (CPU wheel), transformers |
| `requirements-synthcity.txt` | Synthcity models | synthcity>=0.2.12 |

### Model Name Aliases

The training script accepts case-insensitive model names and common aliases:

```bash
# All equivalent
python train_all_compatible_models.py --models CTGAN
python train_all_compatible_models.py --models ctgan
python train_all_compatible_models.py --models BayesianNetwork
python train_all_compatible_models.py --models BN           # shorthand
python train_all_compatible_models.py --models BaysianNetwork  # common typo
python train_all_compatible_models.py --models PATE-CTGAN   # config name
python train_all_compatible_models.py --models PATECTGAN    # registry name
python train_all_compatible_models.py --models GreaT        # paper name
python train_all_compatible_models.py --models great        # lowercase
```

### Synthcity Model Hyperparameters

Synthcity-based models (GREAT, BayesianNetwork, ARF, NFlow) accept plugin-specific
hyperparameters via the config dict. These are passed directly to synthcity's plugin
constructor.

```python
# GREAT - Transformer-based (distilgpt2 by default)
synth = TableSynthesizer('GREAT', config={
    'n_iter': 200,          # Training epochs (default: 100)
    'llm': 'distilgpt2',   # Language model
    'batch_size': 16,       # Training batch size (default: 8)
    'device': 'cuda',       # cpu or cuda
})

# BayesianNetwork - Structure learning with DAG
synth = TableSynthesizer('BayesianNetwork', config={
    'struct_learning_search_method': 'hillclimb',  # hillclimb, pc, tree_search
    'struct_learning_score': 'bic',                # bdeu, bds, bic, k2
    'struct_max_indegree': 6,                      # Max parent nodes (default: 4)
    'encoder_max_clusters': 20,                    # Discretization clusters (default: 10)
})

# ARF - Adversarial Random Forest
synth = TableSynthesizer('ARF', config={
    'num_trees': 50,        # Number of trees (default: 30)
    'max_iters': 20,        # Max iterations (default: 10)
    'min_node_size': 10,    # Min leaf size (default: 5)
})

# NFlow - Normalizing Flows
synth = TableSynthesizer('NFlow', config={
    'n_iter': 2000,         # Training iterations (default: 1000)
    'n_layers_hidden': 2,   # Hidden layers (default: 1)
    'n_units_hidden': 200,  # Units per layer (default: 100)
    'lr': 0.0005,           # Learning rate (default: 0.001)
    'batch_size': 128,      # Batch size (default: 200)
})
```

### Common Commands

```bash
# Quick test
python tests/integration/test_models_comprehensive.py --mode ultra-quick

# Train a model
python train_all_compatible_models.py --dataset insurance --models CTGAN --epochs 50

# Run tests
pytest tests/ -v

# Check GPU
python -c "from stg.gpu_utils import print_gpu_info; print_gpu_info()"
```

### Quick Start Code

```python
import pandas as pd
from stg.tableSynthesizer import TableSynthesizer

df = pd.read_csv('data.csv')

synth = TableSynthesizer('TVAE', config={'epochs': 100, 'batch_size': 32})
synth.fit(df)
synthetic = synth.sample(n=1000, return_dataframe=True)
```

### Privacy-Preserving Models

```python
# Differential privacy with AIM
# preprocessor_eps is a part of epsilon. Columns with decimals need it.
synth = TableSynthesizer('AIM', config={'epsilon': 1.0, 'preprocessor_eps': 0.1})
```

```python
# Differential privacy with DPCART. The total epsilon is the number of columns * epsilon_per_tree.
synth = TableSynthesizer('DPCART', config={
    'epsilon_per_tree': 1.0,
    'domain': {'age': (0, 120), 'smoker': ['no', 'yes']},  # public facts, not read from the data
    'missing_columns': [],                                 # the columns that can have missing values
})
```

> **Warning: read the limits of AIM before you use it for data that needs privacy.**
>
> - `epsilon` is the total cost of one `fit()`, with `delta`. `preprocessor_eps` is the part for the ranges of the numeric columns.
> - Give `domain` for each categorical column, for example `{'age': (0, 120), 'smoker': ['no', 'yes']}`. If not, the categories come from the data, and the guarantee does not cover them. The guarantee also does not cover which columns have missing values.
> - The guarantee starts at the table that `fit()` gets. Z-scores that you made from the raw data are not covered. `main.py` uses such z-scores.
> - For a DataLoader, a `*_zscore` column has the range -4 to 4, and a larger value becomes 4. Give `domain` for a different range.
> - **AIM can make impossible numbers, for example an age below 0.** AIM divides the range of a number into 15 groups of equal width (`n_bins`), and draws a random number in a group. The range -4 to 4 is often wider than the real range. **Give `domain` for each number that has known limits.** For `main.py` and the service modes, use the original name and units in `config.json`: `"domain": {"age": [0, 120], "children": [0, 5]}`. In our test on `insurance.csv` (`epsilon` 10, 3 or 4 runs), the share of rows with a number outside the range of the training rows was 45% without `domain` and 8% with it. On `credit-g`, it was 10% and 7%. The table did not become more useful for prediction. More groups do not solve the problem.
> - Take the limits from public knowledge, and not from the table. A value outside the limits changes to the limit, with no warning, because a warning would show a private fact. AIM still gives numbers with decimals, for example 1.4 children.
> - The conversion of `domain` uses the exact mean and standard deviation of the column. The guarantee does not cover them. A person who has the saved model and knows your limits can calculate both.
> - `seed` has no effect on the training, because a known seed would weaken the guarantee.
> - No privacy expert has reviewed our wrapper around SmartNoise.
> - A model that you saved with an earlier version contains the training table, and cannot be loaded now. Delete the file and train again.

> **Warning: read the limits of DPCART before you use it for data that needs privacy.**
>
> - `epsilon_per_tree` is the cost of **one column**. A table with 7 columns costs 7 times this value. `fit()` prints the total.
> - Give `domain` for each categorical column, and give `missing_columns`. If not, DPCART reads these facts from the data, and the guarantee does not cover them.
> - Do not set `random_state` or `seed`. A person who knows the seed can remove the noise.
> - The guarantee starts at the table that `fit()` gets. Z-scores that you made from the raw data are not covered.
> - No privacy expert has reviewed the mechanism.
> - A model that you saved with an earlier version contains the training table. Delete the file and train again.

> **Warning: read the limits of PATECTGAN before you use it.**
>
> - `epsilon` is the total cost of one `fit()`, with `delta`. The limits of DPCART about `domain`, `missing_columns`, the seed, z-scores and the missing expert review are also true for PATECTGAN.
> - **Give `domain` for each numeric column.** On `insurance.csv` (1,338 rows, 7 columns) with `epsilon` 1 and no `domain`, the noise hid the range of each numeric column, and the numbers were not usable. `fit()` prints a warning if this occurs. With `domain`, or with `epsilon` 10, the model kept the distribution of each column.
> - **The model almost loses the relations between the columns.** On the same table, the correlation of `smoker` and `charges` was -0.11 to 0.08 for `epsilon` 1 to 10. The real value is 0.79. With 10 times more rows, it was 0.10 to 0.27.
> - **A larger `epsilon` or a longer training does not solve this.** We trained a model on the synthetic rows of the same table and measured how well it predicts `charges` (R²). Real rows give 0.81, and a model that always predicts the mean gives about 0. PATECTGAN gave -0.07 with `epsilon` 3, -0.10 with 10, and -0.07 with 1,000. With `epsilon` 100,000 and 10 times more epochs, it gave 0.07. The relations are lost between the teachers and the generator. See [#195](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/issues/195) for the measurements.
> - **If the relations are important, use AIM.** It gave an R² of 0.31 on the same table with `epsilon` 10. DPCART needs a large `epsilon` on a table of this size: it gave -0.03 with `epsilon_per_tree` 1 (7 in total), and 0.67 with 10 (70 in total, which is very weak protection).
> - A checkpoint of an earlier version contains the training rows. Delete the file and train again.

> **Warning: read the limits of TabDiff before you save a model or make a short run.**
>
> - A saved model does not contain the training rows, but it is not private. It contains each different value of each category or text column. If a column has a different value in each row, such as a name or an ID, the file contains all of them, so remove such columns before the training. The file also contains 10 to 1,000 quantiles of each numeric column. Some quantiles are real values, for example the minimum and the maximum. For a table of 10 rows or fewer, they are all the values.
> - With `epochs` of 1 or less, or a table with one column, TabDiff does not train. Its samples are copies of real training rows, and it prints a warning. A saved model then contains the full training table.
> - A model that you saved with an earlier version contains the training table, and cannot be loaded now. Delete the file and train again.

### Model Selection Guide

| Use Case | Recommended Model | Why |
|----------|------------------|-----|
| Quick testing | Identity | Instant, no training |
| General purpose | TVAE | Fast, good quality |
| Large datasets | CTGAN | Handles scale well |
| High quality | TabDDPM | Best generation quality |
| Privacy required | AIM | Differential privacy. Read the limits of AIM above. DPCART needs a large `epsilon` on a small table. PATECTGAN almost loses the relations between columns |
| Imbalanced data | SMOTE | Designed for imbalance |
| Interpretability | CART | Decision tree based |
| Causal modeling | BayesianNetwork | Learns dependencies |
| Complex distributions | AutoDiff | VAE + Diffusion hybrid |
