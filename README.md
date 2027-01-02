# Table Synthesizers

A comprehensive Python library for generating synthetic tabular data using 20 machine learning models behind one pandas interface. Supports GANs, Variational Autoencoders, Diffusion Models, Transformers, Bayesian Networks, LLM-based generation, and privacy-preserving methods with GPU acceleration.

## Features

- **20 Synthesizer Models** - CI tests each model; see [docs/MODEL_STATUS.md](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/MODEL_STATUS.md) for the current status of each one
- **Simple DataFrame Interface** - direct pandas DataFrame input with automatic encoding
- **GPU Acceleration** - CUDA and Apple Silicon (MPS) support with automatic device detection
- **Privacy-Preserving Options** - differential privacy with AIM, DPCART and PATECTGAN. Read the limits in the privacy section below
- **Externalized Configuration** - JSON config files for 16 models, with runtime overrides
- **Iterative Training** - batch training across multiple datasets
- **WandB Integration** - experiment tracking and monitoring
- **Comprehensive Testing** - unit, integration, edge-case, and benchmark test suites
- **Docker Images** - base, gpu, and synthcity images with exact package versions

## Installation

Python 3.10, 3.11 or 3.12. Python 3.13 is not tested yet. The synthcity models need `numpy<2`; all other models also work with NumPy 2.

The package is `table-synthesizers`, and you import it as `stg`.

```bash
pip install table-synthesizers
```

> **Not on PyPI yet.** Until the first release, install from GitHub:
> `pip install "table-synthesizers @ git+https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers.git"`.
> For an extra, write `"table-synthesizers[tabsyn] @ git+https://..."`.
>
> Do not run `pip install stg`. That is a different project (Stochastic Gates), and it uses the same import name.

The core install has 10 models. The other models need an extra:

| Install | Models |
|---------|--------|
| `table-synthesizers` | Identity, CART, DPCART, SMOTE, GaussianCopula, CTGAN, PATECTGAN, TVAE, TabDDPM, AutoDiff |
| `table-synthesizers[tabsyn]` | TabSyn, TabDiff |
| `table-synthesizers[aim]` | AIM |
| `table-synthesizers[tabpfn]` | TabPFGen, TabPFNUnsupervised |
| `table-synthesizers[llm]` | CLLM (needs an OpenAI API key) |
| `table-synthesizers[synthcity]` | ARF, NFlow, BayesianNetwork, GREAT (see the note below) |
| `table-synthesizers[all]` | All of the above, except the synthcity models |
| `table-synthesizers[storage]` | No model. Adds `s3://` paths for run files |

- **PyTorch:** pip installs the default build for your platform. For a specific CUDA version or a CPU-only build, install torch first, for example `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- **synthcity:** it declares dependencies that conflict with current torch, and it has no solution on Python 3.12. If the install fails, use the [synthcity image](#docker-images), or follow the steps in `docker/Dockerfile.synthcity`.
- **AIM on Linux aarch64:** `pac-synth` has no wheel. In a checkout, drop it with `uv pip install -r requirements-aim.txt --override requirements-aim-overrides.txt`.
- **TabSyn and TabDiff** write temporary training files into their installed package folder, so they fail if `site-packages` is read-only.
- **TabSyn does not train** with `epochs` of 1 or less, or with a table of one column. Its samples are then copies of real training rows, and it prints a warning.

### From Source

The training scripts, config files and tests are in the repository only, not in the PyPI package.

```bash
git clone https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers.git
cd table-synthesizers
pip install -e ".[all,dev]"
```

If you have an older checkout installed under the name `stg`, run `pip uninstall stg` first.

The `requirements*.txt` files are the inputs of the Docker images. To install the versions that CI tests, use them with the pin files, for example for the base tier:

```bash
pip install -r requirements.txt -c docker/constraints/torch.txt -c docker/constraints/base.txt
```

### Docker Images

CI publishes three images to GHCR after each merge to main that changes the image inputs (Dockerfiles, requirements, pins, or source).
Each image installs the exact versions in `docker/constraints/`, so a rebuild gives the same packages as the last tested build.

GHCR keeps the 3 newest images of main and each release image (`v*`). `.github/workflows/prune-images.yaml` deletes the others after each publish.
So a `sha-<commit>` tag stops working after some merges. To keep only the newest image of each type on your machine, run `scripts/prune_images.py --local`. It shows the old images. Add `--delete` to delete them.

| Image | Dockerfile | Models |
|-------|------------|--------|
| `ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base` | `docker/Dockerfile.base` | CPU models (torch CPU) |
| `ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-gpu` | `docker/Dockerfile.gpu` | GPU models (torch CUDA 13.0) |
| `ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-synthcity` | `docker/Dockerfile.synthcity` | ARF, NFlow, BayesianNetwork, GREAT |

The images are private. Log in with a GitHub token that has the `read:packages` scope, then pull an image:

```bash
echo "$GITHUB_TOKEN" | docker login ghcr.io -u <your-github-user> --password-stdin
docker pull ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest
```

| Tag | Image |
|-----|-------|
| `latest` | The last build of main. It changes with each publish. |
| `sha-<commit>` | The build of one commit on main |
| `v<version>` | The build of a GitHub release. No release exists yet. |

Each container run does one task. Set one flag to 1 to run one test stage. With no flag, the container trains one model with `main.py`.

| Image | Test flags |
|-------|------------|
| base | `TEST_UNIT_ON`, `TEST_INTEGRATION_ON` |
| gpu | `TEST_GPU_ON`, `TEST_EDGE_ON` |
| synthcity | `TEST_SYNTHCITY_ON` |

```bash
# Run the unit tests that are in the image
docker run --rm -e TEST_UNIT_ON=1 ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest

# Train one model from S3-compatible storage (MinIO here)
docker run --rm \
  -e AWS_ENDPOINT_URL=http://minio.example:9000 \
  -e AWS_ACCESS_KEY_ID=... -e AWS_SECRET_ACCESS_KEY=... \
  -e SYNTHESIZER_CONFIG_PATH=s3://runs/config.json \
  -e TRANSFORMED_DATA_PATH=s3://runs/in \
  -e SYNTHESIZER_OUTPUT_PATH=s3://runs/out \
  ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest

# Train one model from a local folder (demos and proofs of concept only)
docker run --rm -v "$PWD/work":/work \
  -e SYNTHESIZER_CONFIG_PATH=/work/config.json \
  -e TRANSFORMED_DATA_PATH=/work/in \
  -e SYNTHESIZER_OUTPUT_PATH=/work/out \
  ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest
```

- `config.json` has the keys `model` and `N` (the number of rows to sample).
- `TRANSFORMED_DATA_PATH` holds `transform_output.csv`, `checkpoint.json` and `data_info.json`.
- The container writes one run folder, `<SYNTHESIZER_OUTPUT_PATH>/<model>/<run_id>/`, with the samples, `config.json`, `metrics/train.jsonl`, `metrics/system.jsonl` and `manifest.json`. The manifest records the inputs (with SHA-256), the outputs, the times and the image. A run never overwrites a file. Set `STG_RUN_ID` to name the run.
- The file with the samples has the name `{run_id}_{source_filename}_{model}_{N}_{model_version}_{date}.{csv|tsv|parquet}`, for example `r1_insurance_CTGAN_1000_0.1.0_20261231.csv`. **Read the name from `synthetic_data` in `manifest.json`**, and do not split it, because a part can contain `_`. An earlier version always wrote `synthetic_data.csv`.
  - `"source_filename": "insurance.csv"` in `config.json` gives the name of your original table. Without it, the name has `transform_output`.
  - `"output_format": "parquet"` in `config.json` selects the format: `csv` (default), `tsv` or `parquet`.
  - `model_version` is the version of this package. The date is the UTC day.
- Each run makes a new seed, so two runs give different rows. `seed` in `manifest.json` records it. To use it again, put `"seed": <number>` in `config.json`. The rows can still differ on a different machine or with a different version of PyTorch. TabPFGen can give different rows with the same seed, and so can the LLM of CLLM.
  - AIM, DPCART and PATECTGAN get no seed, and `seed` is `null`, because a person who knows the seed can remove the noise that protects the training rows. If you set a seed for DPCART or PATECTGAN, the run uses and records it. Do this only for tests.
- Each of the 3 paths can be a local path or an `s3://bucket/key` URI. S3 works with AWS S3, MinIO and other S3-compatible storage. For storage that is not AWS, set `AWS_ENDPOINT_URL`.
- Give credentials only as environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`), as secret files (`AWS_ACCESS_KEY_ID_FILE`, `AWS_SECRET_ACCESS_KEY_FILE`), or through an IAM role. The run refuses a config file that holds a secret, such as `api_key`. For CLLM, give the OpenAI key as `OPENAI_API_KEY` or as a secret file named by `OPENAI_API_KEY_FILE`. Select the OpenAI model with `llm_model` in the config file, because `model` names the synthesizer. A CLLM run sends rows of the training data to the paid OpenAI API.
- Local storage is for demos and proofs of concept. Set `STG_REQUIRE_OBJECT_STORAGE=1` to refuse local paths.
- `metrics/train.jsonl` has one JSON row for each training step and each epoch: the losses, the learning rate, the gradient norm and the weight norm. CTGAN, TVAE, PATECTGAN, TabDDPM and AutoDiff write a row for each step. AutoDiff adds `phase` (`autoencoder` or `diffusion`).
- TabSyn and TabDiff train in a subprocess, so they write one row for each epoch only. TabSyn adds `phase` (`vae` or `diffusion`). The rows keep the time of the subprocess, but they arrive when the subprocess ends. Thus `steps_per_s` in `metrics/system.jsonl` stays 0 for these 2 models. The other models write no training rows yet.
- `metrics/system.jsonl` has one row at the start, one row every `STG_SYSTEM_METRICS_INTERVAL` seconds (default 10), and one row at the end: steps/s, samples/s, CPU, memory, disk and GPU memory. The run writes both files one time, at the end. If the training fails, the run still writes them, but it writes no manifest.
- The log goes to stderr. Set `STG_LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`; default `INFO`) and `STG_LOG_FORMAT` (`text`, or `json` for one JSON object for each message). The log shows `***` for the values of secret environment variables and secret files.
- If two flags are 1, or the image does not have the stage, the container stops with exit code 2.
- Give extra pytest options in `PYTEST_ADDOPTS`, for example `-e PYTEST_ADDOPTS="-k ctgan"`.
- A command after the image name runs instead of the modes, for example `docker run --rm <image> python -c "import stg"`.

#### Evaluate a run

`STG_TASK=eval` compares the synthetic table of a finished `main.py` run with real data. It writes `metrics/eval.json` into the run folder one time, and changes no other file.

```bash
docker run --rm -v "$PWD/work":/work \
  -e STG_TASK=eval \
  -e STG_EVAL_RUN=/work/out/CTGAN/<run_id> \
  -e TRANSFORMED_DATA_PATH=/work/in \
  -e EVAL_DATA_URI=/work/holdout.csv \
  -e STG_EVAL_TARGET=income \
  ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest
```

- `EVAL_DATA_URI` is a CSV of real rows that the training did not use, with the columns of `transform_output.csv`. **Make it with the transformer of the training table**, or the numbers are wrong.
- `STG_EVAL_TARGET` is optional. It is the original name of the column to predict. Without it, `utility` is `null`.
- `fidelity`: the distance of each column, the mean correlation difference and the similarity score (`similarity_score`). It has the parts of the SDMetrics quality score, but it uses the same groups of numbers for both tables, so it is not equal to the score of the SDMetrics report. The old key `sdmetrics_quality_score` has the same value. Do not use it in new programs, because a later version can remove it. `fidelity_of_the_training_rows` has the same numbers for the real training rows, as a reference.
- `outside_range`: `rows_share` is the share of rows with a number below the minimum or above the maximum of the training rows. `furthest` is the largest distance to that range, where 1 is the full range. A high value can show an impossible number, for example a negative price, but a low value does not exclude one. The `_holdout` numbers are the reference.
- `rare_labels`: `kept_share` shows how much of the rare labels (0.5% to 5% of the training rows) is in the synthetic table. 1 is best, and 0 shows that they are all lost. Too many rows of one label do not hide a lost label. `lost_labels` counts the labels with 20 or more training rows that are not in the synthetic table. The file does not show the labels.
- `utility`: a random forest trains on synthetic rows (`tstr`) or real rows (`trtr`), and the test is on the holdout. `baseline` ignores the features. RMSE and MAE are in the units of the transformed table.
- `privacy`: the rate of exact copies, the share of rows that are closer to a training row than to a holdout row (about 0.5 is expected), and the nearest-neighbor distances.
- The file has numbers only, and no pass or fail. The numbers use the real data, so they are **not differentially private**, also for AIM, PATECTGAN and DPCART. They do not prove that a table is private.

#### Service modes: keep the trained model

`main.py` discards the model at the end of the run. The service modes keep it, so you can sample again without training. They read and write folders only, and they need no network. They support CTGAN, TVAE, TabDDPM, AIM, TabDiff, AutoDiff and TabSyn. The GPU image has all of them. TabDiff and TabSyn with `epochs` of 1 or less, or with a table of one column, do not train, so the service refuses them.

```bash
image=ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-gpu:latest

# Train. in/ holds transform_output.csv, checkpoint.json, data_info.json and an optional config.json
docker run --rm --gpus all --network none -v "$PWD/work":/work \
  -e STG_MODE=train -e STG_MODEL=CTGAN \
  -e STG_INPUT_DIR=/work/in -e STG_MODEL_DIR=/work/model "$image"

# Sample from the kept model, as often as you want (use a new output folder each time)
docker run --rm --gpus all --network none -v "$PWD/work":/work \
  -e STG_MODE=sample -e STG_SAMPLES=1000 \
  -e STG_MODEL_DIR=/work/model -e STG_OUTPUT_DIR=/work/out "$image"
```

- `config.json` changes the default settings of the model (`src/stg/default_configs/default_<model>.json`).
- `train` writes `model.pt`, `run_meta.json` and `metrics/`. The model file does not hold the training rows, but it is not private: see the warnings about saved models below. `run_meta.json` holds the class labels and the standard deviations of the training data.
- `sample` writes the samples, `run.json` and `metrics/`. The file with the samples has the same form of name as in `main.py`, and `synthetic_data` in `run.json` gives the name. `source_filename` and `output_format` come from the `config.json` of the training, and `STG_OUTPUT_FORMAT` changes the format for one run. `model_version` is the package version that trained the model. Without `STG_RUN_ID`, the run gets a unique ID. It first compares the SHA-256 of `model.pt` with the value of the training run. The files of CTGAN, TVAE and PATECTGAN open with a short list of known classes, so a changed file cannot run code. The files of the other models have no such protection, so **use only model files that you trust**. `STG_TRUST_MODEL_FILES=1` turns the protection off, for a file that you made. Set `STG_MODEL_SHA256` to compare with a value that you kept in a different place.
- `sample` fails with exit code 3 if the output is broken: a wrong label, a missing or infinite number, or, for 1,000 rows or more, a column with one class only or a spread below 0.1 or above 10 times the real value. These checks do not measure quality or privacy.
- Each run makes a new seed, so two `sample` runs of one model give different rows. `run_meta.json` and `run.json` record the seed. A `seed` in `config.json` sets the seed of the training. AIM trains without a recorded seed, because a person who knows it can remove the noise. The samples can differ on a different machine or with a different version of PyTorch.
- `STG_MODE=probe` prints the GPU, the driver and the network state.
- Exit codes: 0 success, 1 error, 2 invalid input, 3 broken output. `STG_REASON_FILE` names a file for the reason.

The images install `stg` in editable mode from `/app/src`. Mount your checkout at `/app` to test your own code, as CI does:

```bash
docker run --rm -v "$PWD":/app -w /app \
  ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-base:latest \
  pytest tests/unit -v
```

The published images are for linux/amd64 only. On another platform, build an image locally:

```bash
docker buildx build -f docker/Dockerfile.base -t table-synthesizers-base --load .
```

### GPU Verification

```bash
# Verify GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, MPS: {hasattr(torch.backends, \"mps\") and torch.backends.mps.is_available()}')"

# Print detailed GPU info
python -c "from stg.gpu_utils import print_gpu_info; print_gpu_info()"
```

See the [GPU Acceleration](#gpu-acceleration) section for device selection and batch size.

## Quick Start

### Basic Usage

```python
import pandas as pd
from stg.tableSynthesizer import TableSynthesizer

# Load your data
df = pd.read_csv('your_data.csv')

# Initialize a synthesizer
synthesizer = TableSynthesizer('TVAE', config={
    'epochs': 100,
    'batch_size': 32,
    'embedding_dim': 128
})

# Train the model
synthesizer.fit(df)

# Generate synthetic data as a DataFrame
synthetic_df = synthesizer.sample(n=1000, return_dataframe=True)
print(synthetic_df.head())
```

### Using the Training Script

The commands in this section and the next one need a [source checkout](#from-source).

```bash
# Train a single model on a dataset
python train_all_compatible_models.py \
    --dataset insurance \
    --models CTGAN \
    --epochs 50 \
    --samples 1000

# Train all GPU-optimized models
python train_all_compatible_models.py \
    --dataset insurance \
    --group gpu \
    --epochs 50

# Train on multiple datasets iteratively
python train_all_compatible_models.py \
    --data_folder ./datasets \
    --iterate_datasets \
    --models CTGAN TVAE \
    --epochs 50

# Select a specific model for training
python train_all_compatible_models.py \
    --dataset insurance \
    --select-training-model TVAE
```

### Using Configuration Files

```bash
# Train with default config (src/stg/default_configs/default_CTGAN.json)
python train_all_compatible_models.py --dataset insurance --models CTGAN

# Train with custom config directory
python train_all_compatible_models.py \
    --dataset insurance \
    --config_dir ./my_configs \
    --models CTGAN

# Override config values at runtime
python train_all_compatible_models.py \
    --dataset insurance \
    --models CTGAN \
    --epochs 100 \
    --batch_size 256
```

See [config/README.md](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/config/README.md) for configuration details.

## Available Synthesizers

> **Before you use a model:** read the [open issues with the label bug](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/issues?q=is%3Aissue+is%3Aopen+label%3Abug). Some of them affect the quality of the output or the privacy.

### Core Models

| Model | Type | Device | Description |
|-------|------|--------|-------------|
| **Identity** | Baseline | CPU | Returns training samples (for testing/baselines) |
| **TVAE** | VAE | GPU | Tabular Variational AutoEncoder |
| **SMOTE** | Statistical | CPU | Synthetic Minority Oversampling Technique |
| **CART** | Tree | CPU | Decision tree-based synthesis |
| **DPCART** | Tree | CPU | Decision trees with differential privacy |
| **AIM** | DP | CPU | Adaptive and Iterative Mechanism |

#### SMOTE and rare labels

SMOTE makes each sample from a real row and one of its nearest neighbors. For a text column, standard SMOTE takes the most frequent label of the nearest rows. A rare label almost never wins this vote, so it becomes rarer, or it disappears. On six real tables, labels with a share of 0.5% to 5% kept only 46% of their share.

If rare labels are important, set `label_method` to `two_rows`. Each label then comes from one of the two rows that make the sample. On the same tables, the rare labels kept 87% of their share, and none disappeared.

```python
synthesizer = TableSynthesizer("SMOTE", config={"label_method": "two_rows"})
```

The default is `vote`, which is standard SMOTE. Read these limits before you use `two_rows`:

- It is not standard SMOTE. Do not compare its results with papers that use standard SMOTE.
- It does not make the samples more private. On three of the six tables, the samples were a little nearer to the training rows than with `vote`.
- In a table with only text columns, both methods can copy many training rows, and `two_rows` can copy more. In one such table, the copies increased from 27% to 47%.

### Advanced Deep Learning Models

| Model | Type | Device | Description |
|-------|------|--------|-------------|
| **TabDDPM** | Diffusion | GPU | Diffusion model for tabular data |
| **AutoDiff** | VAE+Diffusion | GPU | VAE + Diffusion hybrid |
| **CTGAN** | GAN | GPU | Conditional GAN |
| **PATECTGAN** | GAN | GPU | GAN with differential privacy (PATE). It almost loses the relations between columns |
| **TabSyn** | Hybrid | GPU | Advanced tabular synthesis (VAE + Diffusion) |
| **LTM_VAE** | VAE | GPU | Latent Table Model wrapper (see the note below) |
| **TabDiff** | Diffusion | GPU | Mixed-type diffusion model (vendored from the official TabDiff code) |

> **Note:** `src/stg/LTM_VAE.py` is not on main yet (PR #19), so `LTM_VAE` is not available and CI skips its tests.

### Statistical, TabPFN-Based, and LLM-Based Models

| Model | Type | Device | Description |
|-------|------|--------|-------------|
| **GaussianCopula** | Statistical | CPU | SDV GaussianCopula wrapper (sdv 1.x and 2.x) |
| **TabPFGen** | TabPFN-based | CPU/GPU | TabPFGen-style synthesizer. The samples are almost copies of real rows |
| **TabPFNUnsupervised** | TabPFN-based | GPU | Unsupervised generator from TabPFN-extensions |
| **CLLM** | LLM | API | LLM-based synthesizer that uses the OpenAI API (needs an API key) |

CLLM can also use a local server with the OpenAI API, such as vLLM. The table then stays on your computer.

```bash
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=...   # the key of the local server, or any text if it has no key
```

```python
synth = TableSynthesizer('CLLM', config={
    'llm_model': 'Qwen3.5-35B-A3B-FP8',   # the name that the server gives to the model
    # More settings for the server. Qwen writes its thinking into the answer. CLLM needs only the rows, so turn it off:
    'extra_body': {'chat_template_kwargs': {'enable_thinking': False}},
})
```

### Synthcity-Based Models

| Model | Type | Device | Description |
|-------|------|--------|-------------|
| **ARF** | Tree | CPU | Adversarial Random Forest |
| **NFlow** | Flow | GPU | Normalizing Flows |
| **BayesianNetwork** | Probabilistic | CPU | Bayesian network synthesis |
| **GREAT** | Transformer | GPU | GeneRative fEAture Transformer |

All synthcity models accept plugin-specific hyperparameters via the config dict:

```python
# Tune BayesianNetwork structure learning
synthesizer = TableSynthesizer('BayesianNetwork', config={
    'struct_learning_search_method': 'hillclimb',  # hillclimb, pc, tree_search
    'struct_learning_score': 'bic',                # bdeu, bds, bic, k2
    'struct_max_indegree': 6,
    'encoder_max_clusters': 20,
})

# Tune GREAT transformer training
synthesizer = TableSynthesizer('GREAT', config={
    'n_iter': 200,
    'batch_size': 16,
    'device': 'cuda',
})
```

See [docs/CLAUDE.md](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/CLAUDE.md#synthcity-plugin-parameter-passthrough) for all available parameters.

## Architecture

### 1. Class abstraction

Every model inherits `BaseSynthesizer` and implements two required hooks — `_train()` and `_generate()` — plus
optional overrides for custom encoding, decoding, and checkpointing. `TableSynthesizer` is *not* a subclass: it's
a factory that holds one `BaseSynthesizer` instance as `self.model` and delegates every call to it.

```mermaid
classDiagram
    direction TB

    class BaseSynthesizer {
        <<abstract>>
        +encoders : dict
        +feature_names : list
        +__init__(data_info, epochs, seed)
        +train(data, batch_size)
        +fit(data, batch_size)
        +sample(n, return_dataframe)
        +generate(n, condition)
        +train_from_csv(path)
        +train_from_parquet(path)
        +decode_samples(samples)
        +get_state()
        +load_state(checkpoint)
        #_train(train_data)*
        #_generate(n, condition)*
        #_encode_dataframe(df)
        #start_threading()
        #stop_threading()
    }

    class TableSynthesizer {
        <<factory>>
        +model : BaseSynthesizer
        +__init__(model, config, data_info)
        +fit(data, batch_size)
        +sample(n, condition, return_dataframe)
        +register_model(new_models)$
        +get_registered_models()$
    }

    namespace CoreBaseline {
        class Identity
        class CARTSynthesizer
        class DPCARTSynthesizer
        class SMOTESynthesizer
    }

    namespace GAN_VAE {
        class CTGAN
        class PATECTGAN
        class TVAE
        class GaussianCopulaSynthesizer
    }

    namespace Diffusion {
        class TabDiffSynthesizer
        class TabDDPM
        class AutoDiffSynthesizer
        class TabSynSynthesizer
    }

    namespace PrivacyPreserving {
        class AIM
    }

    namespace FoundationModelBased {
        class TabPFGenSynthesizer
        class TabPFNUnsupervisedSynthesizer
    }

    namespace SynthcityBacked {
        class BayesianNetworkSynthesizer
        class GREATSynthesizer
        class ARFSynthesizer
        class NFlowSynthesizer
    }

    namespace LLMBased {
        class CLLMSynthesizer
    }

    BaseSynthesizer <|-- Identity
    BaseSynthesizer <|-- CARTSynthesizer
    BaseSynthesizer <|-- DPCARTSynthesizer
    BaseSynthesizer <|-- SMOTESynthesizer
    BaseSynthesizer <|-- CTGAN
    BaseSynthesizer <|-- PATECTGAN
    BaseSynthesizer <|-- TVAE
    BaseSynthesizer <|-- GaussianCopulaSynthesizer
    BaseSynthesizer <|-- TabDiffSynthesizer
    BaseSynthesizer <|-- TabDDPM
    BaseSynthesizer <|-- AutoDiffSynthesizer
    BaseSynthesizer <|-- TabSynSynthesizer
    BaseSynthesizer <|-- AIM
    BaseSynthesizer <|-- TabPFGenSynthesizer
    BaseSynthesizer <|-- TabPFNUnsupervisedSynthesizer
    BaseSynthesizer <|-- BayesianNetworkSynthesizer
    BaseSynthesizer <|-- GREATSynthesizer
    BaseSynthesizer <|-- ARFSynthesizer
    BaseSynthesizer <|-- NFlowSynthesizer
    BaseSynthesizer <|-- CLLMSynthesizer

    TableSynthesizer o-- BaseSynthesizer : holds as self.model
```

> `LTM_VAE` is registered in code behind `LTM_VAE_AVAILABLE`, but `src/stg/LTM_VAE.py` is excluded via `.gitignore`
> ("Exclude LTM-VAE module until further notice") and isn't present in a normal checkout, so it's omitted above as
> not currently relevant on `main`.

### 2. Data flow

A DataFrame goes in, gets encoded into a numeric tensor, trains a model-specific network, and — on sampling —
the reverse encoders turn generated tensors back into a DataFrame with the original columns, dtypes, and
categories.

```mermaid
flowchart TD
    A(["pandas DataFrame"]) --> B["TableSynthesizer(model_name, config)"]
    B --> C[".fit(df)"]
    C --> D["BaseSynthesizer.train()"]
    D --> E["start_threading()"]
    E --> F{"input is DataFrame?"}
    F -- yes --> G["_prepare_dataloader_from_dataframe()"]
    G --> H["_encode_dataframe(df)"]
    H --> I["MinMaxScaler → numeric cols<br/>OneHotEncoder → categorical cols<br/>(or a model's _custom_encode_dataframe)"]
    I --> J["encoded_df + data_info<br/>(transform_info metadata per column)"]
    J --> K["torch.tensor → SimpleTensorDataset → DataLoader"]
    F -- "no, already a DataLoader" --> K
    K --> L["model._train(dataloader)<br/>(subclass-specific training loop)"]
    L --> M["stop_threading()"]
    M --> N(["trained model state<br/>(weights + self.encoders)"])

    N --> O[".sample(n, return_dataframe=True)"]
    O --> P["model.generate(n, condition)"]
    P --> Q["model._generate(n, condition)<br/>(subclass-specific)"]
    Q --> R(["raw torch.Tensor samples"])
    R --> S{"return_dataframe?"}
    S -- "True" --> T["model.decode_samples(tensor)<br/>inverse MinMax / inverse OneHot"]
    T --> U(["synthetic pandas DataFrame"])
    S -- "False" --> V(["raw torch.Tensor"])

    classDef io fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e;
    class A,N,R,U,V io;
```

### 3. Model registry & train / fit / generate

`DEFAULT_MODELS` is a plain `name → class` dict, populated at import time. Optional-dependency models only
register themselves if their import succeeded, guarded by a per-model `*_AVAILABLE` flag (e.g.
`if TABDDPM_AVAILABLE: DEFAULT_MODELS["TabDDPM"] = TabDDPM`). `TableSynthesizer.fit()`/`.sample()` are thin
delegation — all the real logic lives in `BaseSynthesizer` and its subclasses.

```mermaid
sequenceDiagram
    actor User
    participant TS as TableSynthesizer
    participant Reg as DEFAULT_MODELS
    participant M as Model instance
    participant Base as BaseSynthesizer

    Note over Reg: built at module import:<br/>try/except ImportError sets<br/>each *_AVAILABLE flag

    User->>TS: TableSynthesizer("TVAE", config)
    TS->>Reg: DEFAULT_MODELS["TVAE"]
    Reg-->>TS: TVAE class
    TS->>M: TVAE(data_info=None, **config)
    M-->>TS: self.model = instance

    rect rgba(3, 105, 161, 0.08)
    User->>TS: fit(df)
    TS->>M: model.train(df, batch_size)
    M->>Base: BaseSynthesizer.train()
    Base->>Base: encode df → DataLoader
    Base->>M: self._train(dataloader)
    Note right of M: subclass-specific<br/>training loop
    end

    rect rgba(3, 105, 161, 0.08)
    User->>TS: sample(n, return_dataframe=True)
    TS->>M: model.generate(n, condition)
    M->>Base: BaseSynthesizer.generate()
    Base->>M: self._generate(n, condition)
    M-->>Base: tensor
    Base->>M: decode_samples(tensor)
    M-->>TS: pandas DataFrame
    end
    TS-->>User: synthetic DataFrame
```

Registering a custom model requires only `issubclass(MyModelClass, BaseSynthesizer)`:

```python
TableSynthesizer.register_model({"MyModel": MyModelClass})
synth = TableSynthesizer("MyModel", cfg)
```

## Repository Structure

```
table-synthesizers/
├── src/stg/                       # Main library code
│   ├── base.py                    # BaseSynthesizer abstract class
│   ├── tableSynthesizer.py        # Factory class for model selection
│   ├── config_manager.py          # Configuration management
│   ├── data_loader/               # File data loading interface
│   ├── data_manager.py            # Unified data storage
│   ├── metrics_manager.py         # Metrics tracking
│   ├── wandb_manager.py           # WandB integration
│   ├── gpu_utils.py               # GPU detection and utilities
│   ├── zero_workaround.py         # libzero replacement
│   ├── identity/                  # Identity baseline
│   ├── TVAE/                      # Tabular VAE
│   ├── CTGAN/                     # Conditional GAN
│   ├── PATECTGAN/                 # GAN with differential privacy (PATE)
│   ├── TabDDPM/                   # Diffusion model
│   ├── TabSyn/                    # Advanced tabular synthesis
│   ├── AutoDiff/                  # VAE + Diffusion hybrid
│   ├── TabDiff/                   # Mixed-type diffusion (vendored)
│   ├── GaussianCopula/            # SDV GaussianCopula wrapper
│   ├── TabPFGen/                  # TabPFGen-style synthesizer
│   ├── TabPFNUnsupervised/        # TabPFN-extensions generator
│   ├── CLLM/                      # LLM-based synthesizer (OpenAI API)
│   ├── SMOTE/                     # Oversampling
│   ├── CART/                      # Decision tree
│   ├── DPCART/                    # Decision trees with differential privacy
│   ├── AIM/                       # Adaptive Iterative Mechanism
│   ├── BayesianNetwork/           # Bayesian network (synthcity)
│   ├── ARF/                       # Adversarial Random Forest (synthcity)
│   ├── NFlow/                     # Normalizing flows (synthcity)
│   ├── GREAT/                     # Transformer-based (synthcity)
│   └── default_configs/           # Default settings, one JSON file for each model
├── config/                        # Configuration guide and templates
├── tests/                         # Test suite
│   ├── unit/                      # Unit tests per model
│   └── integration/               # Integration and end-to-end tests
├── docs/                          # Documentation and MODEL_STATUS.md
├── docker/                        # Dockerfiles and constraints/ (exact versions)
├── scripts/                       # CI helpers (model status, freeze_image.py)
├── .github/workflows/             # CI (ci-cd.yaml), image publish and PyPI publish
├── train_all_compatible_models.py # Main multi-model training script
├── run_comprehensive_tests.sh     # Test runner script
├── requirements*.txt              # Inputs of the Docker images
├── setup.cfg                      # Package metadata, version and extras
└── pyproject.toml                 # Build system and pytest settings
```

## Testing

CI (`.github/workflows/ci-cd.yaml`) runs on each PR and on each push to main:

- A PR tests only the models that it changes. A change to shared code (for example `base.py`, the Dockerfiles, or the requirements) tests all models.
- The stages are Unit, Integration, Edge Case, GPU (CPU fallback), and Synthcity. The synthcity models run only in the synthcity image. The other stages start together after the unit tests, and the GPU stage runs in parallel parts. On `main`, the quality test trains each model with five seeds, one part for each seed. A pull request uses one seed.
- A weekly run (Mondays 06:00 UTC) tests every model.
- After each run on main, a bot writes [docs/MODEL_STATUS.md](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/MODEL_STATUS.md): the test status of each model in each stage, quality numbers (AUC-ROC, F1, R², similarity), the image versions, and the GHCR publish result.

To run the tests locally:

```bash
# Run all tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v

# Comprehensive test script with categories
./run_comprehensive_tests.sh              # All tests
./run_comprehensive_tests.sh --core       # Core algorithms
./run_comprehensive_tests.sh --stable     # CART, DPCART, SMOTE
./run_comprehensive_tests.sh --experimental  # TabSyn, AutoDiff, CTGAN

# Test specific models
./run_comprehensive_tests.sh TVAE TabDDPM

# Quick comprehensive model test
python tests/integration/test_models_comprehensive.py --mode ultra-quick
```

## Privacy-Preserving Synthesis

```python
# AIM with differential privacy
synthesizer = TableSynthesizer('AIM', config={
    'epsilon': 1.0,
    'delta': 1e-9,
    'rounds': 100,
    'max_model_size': 80,
    'preprocessor_eps': 0.1  # part of epsilon, needed for continuous columns
})
```

> **AIM accepts numbers and text.** With `return_dataframe=True`, `sample(n)` gives the types of the input. If not, it gives a tensor, where a text category is its position in the sorted categories. Set `preprocessor_eps` if a column has decimals.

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

> **Warning: read the limits of CART before you share its samples or a saved model.**
>
> - CART has no privacy guarantee. Each value of a sample is a real value of its column. So the samples contain real names, phone numbers and IDs, if the table has them. `fit()` prints a warning about a column of text or whole numbers with 95% or more different values. It cannot find an ID that was changed to z-scores, as in the tables that `main.py` reads. Remove such columns before the training.
> - `min_samples_leaf` is the minimum number of training rows in each leaf. The default is 5% of the rows, from 10 to 30. With a value smaller than 10, many samples can be copies of real training rows, and `fit()` prints a warning. In earlier versions the value was always 1. With no `max_depth`, all samples of our test tables were then copies.
> - A table with few free columns still gives some copies. In the Titanic table (half of it, 523 rows), 8% of the samples were equal to a training row that occurs only once, and 4% is expected by chance. `fit()` checks up to 1,000 samples and prints a warning if more than 5% are such copies. A larger `min_samples_leaf` gives fewer copies, but in a small table it removes the relations between the columns. With one column, all samples are copies.
> - A saved model does not contain the training rows, but it is not private. It contains all the values of each numeric column, and each different value of each category or text column. Remove columns such as names and IDs before the training. A person can possibly build some training rows again from the file, mainly with a small `min_samples_leaf` or a table with many columns.
> - A model that you saved with an earlier version contains the full training table. Load it, save it again, and delete the old file.

> **Warning: a saved model is not private, and some models contain real training rows.**
>
> - SMOTE, TabPFGen, TabPFNUnsupervised and Identity contain **the full training table**, because they need it to make samples. This is also true for TabSyn and TabDiff with `epochs` of 1 or less, or with a table of one column. The save prints a warning. Do not share these files.
> - CLLM contains a few real rows (`n_examples`), because its prompt shows them. A saved CLLM model does not contain the API key, so set `OPENAI_API_KEY` before you use a loaded model. A pickle from an earlier version can contain the key. BayesianNetwork has one state for each different value of a column. If a value has fewer than 10 rows, the network can show real rows. GaussianCopula with the `gaussian_kde` distribution contains the training columns. The save prints a warning in these cases.
> - ARF, AutoDiff, CTGAN, GaussianCopula, GREAT, NFlow, TabDDPM, TabSyn and TVAE do not contain the training rows. The files still contain facts from the table, such as the limits of each numeric column and the labels of each text column. AutoDiff, TabDDPM and TabSyn keep up to 1,000 sorted values of each numeric column, and many of them can be real values. GREAT keeps all values of the last column. Remove columns such as names and IDs before the training.
> - A file from an earlier version can contain the full training table. Load it, save it again, and delete the old file. AutoDiff cannot load such a file if the table has a text column, so train that model again.

> **Warning: read the limits of TabDiff before you save a model or make a short run.**
>
> - A saved model does not contain the training rows, but it is not private. It contains each different value of each category or text column. If a column has a different value in each row, such as a name or an ID, the file contains all of them, so remove such columns before the training. The file also contains 10 to 1,000 quantiles of each numeric column. Some quantiles are real values, for example the minimum and the maximum. For a table of 10 rows or fewer, they are all the values.
> - With `epochs` of 1 or less, or a table with one column, TabDiff does not train. Its samples are copies of real training rows, and it prints a warning. A saved model then contains the full training table.
> - A model that you saved with an earlier version contains the training table, and cannot be loaded now. Delete the file and train again.

## GPU Acceleration

GPU-accelerated models achieve 10-50x speedup over CPU:

| Model | GPU Speedup | GPU Memory |
|-------|------------|------------|
| CTGAN | 15-30x | 2-4 GB |
| TVAE | 10-20x | 1-2 GB |
| TabDDPM | 20-40x | 4-8 GB |
| PATECTGAN | 10-25x | 2-4 GB |
| AutoDiff | 15-30x | 4-8 GB |
| GREAT | 20-35x | 4-8 GB |
| NFlow | 10-20x | 2-4 GB |

```python
from stg.gpu_utils import detect_best_device, get_optimal_batch_size

# Auto-detect best device (CUDA > MPS > CPU)
device = detect_best_device()

# Get optimal batch size based on GPU memory
batch_size = get_optimal_batch_size(dataset_size=10000)
```

## WandB Integration

```bash
# Set up WandB
export WANDB_API_KEY="your_api_key"

# Train with WandB logging
python train_all_compatible_models.py \
    --dataset insurance \
    --models CTGAN \
    --wandb_project my-experiments
```

See `src/stg/wandb_manager.py` for the options.

`main.py` can also send the metrics of a run to W&B:

1. Install the package: `pip install "table-synthesizers[wandb]"`. The images do not have it.
2. Set `STG_WANDB=1`, or use `--with-wandb`. A `WANDB_API_KEY` alone sends nothing.
3. Give the key as `WANDB_API_KEY` or `WANDB_API_KEY_FILE`. Set `WANDB_MODE=offline` to write local files only. `WANDB_PROJECT` and `WANDB_ENTITY` select the target.

At the end of the run, W&B gets the rows of both metrics files and the run config. It gets no rows of the table. If the config has a list of categories (`domain`), W&B gets that list. If W&B has a problem, the run is still complete, and the log shows a warning.

## Documentation

Full documentation is available in the [docs/](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/tree/main/docs/) directory:

- [Documentation Index](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/README.md) - Complete guide listing
- [Model Status](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/MODEL_STATUS.md) - Test status of each model, written by CI
- [Configuration Guide](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/config/README.md) - Model configuration system
- [Development Guide](https://github.com/UCLA-Trustworthy-AI-Lab/table-synthesizers/blob/main/docs/CLAUDE.md) - Contributing and architecture

## Contributing

1. Follow the architecture patterns in `BaseSynthesizer`
2. Implement `_train()` and `_generate()` methods in your synthesizer
3. Add a default config in `config/default_YOUR_MODEL.json`
4. Add unit tests in `tests/unit/test_your_model.py`
5. Add integration tests in `tests/integration/test_your_model_integration.py`
6. Update documentation
7. Open a PR to main. Main is protected: a PR can merge only when these checks pass:
   Detect Changes, Unit Tests, Integration Tests, Edge Case Tests, GPU Tests (CPU Fallback), and Synthcity Tests.
8. To change a package version in the images, edit `docker/constraints/`, or rebuild an image and run `scripts/freeze_image.py`. CI then tests the new versions in the PR.

### Releasing

`.github/workflows/publish-pypi.yaml` builds the package, installs the wheel, trains a model with it, and uploads it.

1. Set `version` in `setup.cfg` and merge it to main.
2. For a rehearsal, run the workflow by hand. It uploads to TestPyPI.
3. Publish a GitHub release with the tag `v<version>`. The workflow uploads to PyPI. A version can never be uploaded twice.
   `.github/workflows/publish-images.yaml` also publishes the three images with the same tag. It does not move `latest`.

## Citation

If you use this library in your research, please cite:

```bibtex
@inproceedings{son2026synthony,
  title={{SYNTHONY}: A Stress-Aware, Intent-Conditioned Agent for Deep Tabular Generative Models Selection},
  author={Hochan Son and Xiaofeng Lin and Jason Ni and Guang Cheng},
  booktitle={ICLR 2026 2nd Workshop on Deep Generative Model in Machine Learning: Theory, Principle and Efficacy},
  year={2026},
}
```

## License

This project is dual-licensed under Apache-2.0 OR MIT.

- See `LICENSE-APACHE` for the Apache License, Version 2.0.
- See `LICENSE-MIT` for the MIT License.

## Attribution

This project integrates components inspired by:

- [SynthCity](https://github.com/vanderschaarlab/synthcity) (VanderSchaar Lab) - Apache License 2.0
- [TabSyn](https://github.com/amazon-science/tabsyn) (Amazon Science) - Apache License 2.0
- [AutoDiffusion](https://github.com/UCLA-Trustworthy-AI-Lab/AutoDiffusion) (UCLA Trustworthy AI Lab)
- [TabDiff](https://github.com/MinkaiXu/TabDiff) - MIT License
- [TabDDPM](https://github.com/yandex-research/tab-ddpm) (Yandex Research) - MIT License
- [SmartNoise SDK](https://github.com/opendp/smartnoise-sdk) (OpenDP) - MIT License (PATECTGAN)
- [CTGAN](https://github.com/sdv-dev/CTGAN) (SDV)

If you are an author or maintainer of any cited project and prefer a different attribution format, please open an issue.
