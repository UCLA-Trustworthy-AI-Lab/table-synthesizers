import sys
import os
import torch
import hashlib
import json
import uuid
from datetime import datetime, timezone
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import argparse
import io

# Use src/ next to this file when stg is not installed (the images install it).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from stg import log_setup, run_seed, sample_file, storage, wandb_export
from stg.log_setup import SECRET_KEY
from stg.private_table import domain_in_table_units
from stg.run_metrics import Recorder, SystemMonitor
from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

class CustomTensorDataset(Dataset):
    def __init__(self, data_tensor):
        self.data_tensor = data_tensor

    def __len__(self):
        return self.data_tensor.size(0)

    def __getitem__(self, idx):
        return self.data_tensor[idx]


# Models that ONLY support DataFrame input (not DataLoader).
# These models have their own internal encoding/preprocessing.
DATAFRAME_MODELS = [
    'smote', 'smotesynthesizer',
    'cart', 'cartsynthesizer',
    'dpcart', 'dpcartsynthesizer',
    'arf', 'arfsynthesizer',
    'nflow', 'nflowsynthesizer',
    'bayesiannetwork', 'bayesiannetworksynthesizer',
    'great', 'greatsynthesizer',
    'tabsyn', 'tabsynsynthesizer',
    'autodiff', 'autodiffsynthesizer',
    'tabdiff', 'tabdiffsynthesizer',
    'tabpfgen', 'tabpfgensynthesizer',
    'cllm', 'cllmsynthesizer',
    'gaussiancopula', 'gaussiancopulasynthesizer',
    'tabpfnunsupervised', 'tabpfnunsupervisedsynthesizer',
]


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record(uri, data, **extra):
    return {"uri": uri, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), **extra}


def _read_input(uri, label, inputs, name):
    if not storage.exists(uri):
        raise FileNotFoundError(f"{label} not found at {uri}")
    data = storage.read_bytes(uri)
    inputs[name] = _record(uri, data)
    return data


MAX_MONITOR_INTERVAL = 86400
# Every file that a run can write. If one exists, the run ID is used (also by a failed run).
# The name of the samples has the date, so it is not here. The run writes the metrics files before it.
RUN_FILES = ('manifest.json', 'synthetic_data.csv', 'config.json',
             'metrics/train.jsonl', 'metrics/system.jsonl')


def _monitor_interval():
    value = os.environ.get('STG_SYSTEM_METRICS_INTERVAL', '10')
    try:
        interval = float(value)
    except ValueError:
        interval = 0.0
    if not 0 < interval <= MAX_MONITOR_INTERVAL:
        raise ValueError("STG_SYSTEM_METRICS_INTERVAL must be a number of seconds above 0 "
                         f"and not more than {MAX_MONITOR_INTERVAL}, not {value!r}")
    return interval


def _write_metrics(run_dir, recorder, outputs):
    for name, data in (("metrics/train.jsonl", recorder.train_jsonl()),
                       ("metrics/system.jsonl", recorder.system_jsonl())):
        uri = storage.join(run_dir, name)
        storage.write_bytes(uri, data)
        outputs[name] = _record(uri, data, rows=len(data.splitlines()))


def main():
    parser = argparse.ArgumentParser(
        description='Table Synthesizers - train one model and write one run folder',
        epilog='Each path can be a local path or an s3:// URI. The run writes '
               '<output>/<model>/<run_id>/: the samples, config.json, metrics/train.jsonl, '
               'metrics/system.jsonl and manifest.json. Set STG_SYSTEM_METRICS_INTERVAL to the '
               'seconds between system samples (default 10). '
               'Set STG_LOG_LEVEL (default INFO) and STG_LOG_FORMAT (text or json) for the log on stderr. '
               'Set STG_TASK=eval to compare a finished run with real data (stg/evaluate.py). '
               'Set STG_RUN_ID to name the run. Set STG_REQUIRE_OBJECT_STORAGE=1 to refuse local paths.')
    parser.add_argument('--profile', default='quick', choices=['quick', 'default', 'production'],
                       help='Configuration profile to use')
    parser.add_argument('--with-wandb', action='store_true',
                       help='Also send the metrics and the config to Weights & Biases (same as STG_WANDB=1)')
    parser.add_argument('--template', type=str, default=None,
                       help='Configuration template to apply')
    parser.add_argument('--select-training-model', type=str, default=None,
                       choices=sorted(DEFAULT_MODELS),
                       help='Select training model algorithm (overrides config file)')
    parser.add_argument('--config-path', type=str, default=None,
                       help='Path or URI of the config file')
    parser.add_argument('--transformed-data-path', type=str, default=None,
                       help='Path or URI of the transformed data folder')
    parser.add_argument('--synthesizer-output-path', type=str, default=None,
                       help='Path or URI of the output root')
    args = parser.parse_args()
    log_setup.setup()

    task = os.environ.get('STG_TASK') or 'train'
    if task not in ('train', 'eval'):
        raise ValueError(f"STG_TASK must be train or eval, not {task!r}.")
    if task == 'eval':
        from stg import evaluate
        evaluate.run()
        return

    print("="*80)
    print("TABLE SYNTHESIZERS - Training with Management System")
    print("="*80)

    # Prioritize args, fallback to env vars
    config_path = args.config_path or os.environ.get('SYNTHESIZER_CONFIG_PATH')
    transformed_data_path = args.transformed_data_path or os.environ.get('TRANSFORMED_DATA_PATH')
    output_path = args.synthesizer_output_path or os.environ.get('SYNTHESIZER_OUTPUT_PATH')

    if not config_path:
        raise ValueError("Config path must be provided via --config-path or SYNTHESIZER_CONFIG_PATH env var")
    if not transformed_data_path:
         raise ValueError("Transformed data path must be provided via --transformed-data-path or TRANSFORMED_DATA_PATH env var")
    if not output_path:
        raise ValueError("Output path must be provided via --synthesizer-output-path or SYNTHESIZER_OUTPUT_PATH env var")
    for location in (config_path, transformed_data_path, output_path):
        storage.check_allowed(location)
    monitor_interval = _monitor_interval()
    use_wandb = wandb_export.enabled(flag=args.with_wandb)
    if use_wandb:
        wandb_export.check()

    started_at = _now()
    inputs = {}

    # Load the config JSON
    if not storage.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    config = json.loads(_read_input(config_path, "Config file", inputs, "config.json"))
    # Secrets come only from the environment (stg.storage), never from the run config.
    secrets = sorted(k for k in config if SECRET_KEY.search(str(k)))
    if secrets:
        raise ValueError(f"The config file must not hold secrets: {secrets}. "
                         "Give secrets as environment variables or *_FILE secret files.")
    model = config.get('model')
    N = config.get('N')
    if model is None or N is None:
        raise ValueError("The config file must contain 'model' and 'N' keys.")

    # Override model if --select-training-model is provided
    if args.select_training_model:
        print(f"🔄 Overriding model from config: '{model}' -> '{args.select_training_model}'")
        model = args.select_training_model

    run_id = os.environ.get('STG_RUN_ID') or (
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{model}-{uuid.uuid4().hex[:8]}")
    run_dir = storage.join(output_path, model, run_id)
    model_config, source, output_format = sample_file.settings(config)
    model_config, seed = run_seed.settings(model, model_config)

    def samples_name(rows):
        return sample_file.name(run_id, source, model, rows, sample_file.package_version(),
                                datetime.now(timezone.utc), output_format)
    samples_name(N)   # a wrong name must stop the run before the training
    if storage.exists(storage.join(run_dir, 'manifest.json')):
        raise storage.StorageError(f"The run {run_dir} already exists. A run never overwrites a run.")
    if any(storage.exists(storage.join(run_dir, name)) for name in RUN_FILES):
        raise storage.StorageError(f"The run {run_dir} already exists, with no manifest: an earlier run "
                                   "with this ID failed and left files. Use a new STG_RUN_ID.")

    data_csv_file = storage.join(transformed_data_path, 'transform_output.csv')
    checkpoint_file = storage.join(transformed_data_path, 'checkpoint.json')
    data_info_file = storage.join(transformed_data_path, 'data_info.json')

    # Load the DataFrame from CSV
    df = pd.read_csv(io.BytesIO(_read_input(data_csv_file, "Data CSV file", inputs, "transform_output.csv")))

    # Normalize model name for comparison
    model_key = model.lower() if isinstance(model, str) else ''

    if model_key in DATAFRAME_MODELS:
        print(f"Model '{model}' detected: Using DataFrame input directly.")
        # Verify DataFrame content before passing
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        training_data = df
    else:
        # Legacy behavior: Convert to Tensor DataLoader
        print(f"Model '{model}' detected: Converting to Tensor DataLoader.")
        try:
            # Attempt to convert to float tensors - this assumes all data is numerical!
            tensor_data = torch.tensor(df.values, dtype=torch.float32)
            custom_dataset = CustomTensorDataset(tensor_data)
            training_data = DataLoader(custom_dataset, batch_size=32, shuffle=True)
            print("DataLoader created successfully from CSV.")
        except ValueError as e:
            # Catch conversion errors (e.g., strings in data)
            raise ValueError(f"Failed to convert data to FloatTensor for model '{model}'. "
                           f"Ensure all data is numerical or use a model that supports DataFrames. Error: {e}")

    checkpoint = json.loads(_read_input(checkpoint_file, "Checkpoint file", inputs, "checkpoint.json"))
    print("checkpoint loaded successfully.")
    data_info = json.loads(_read_input(data_info_file, "Data info file", inputs, "data_info.json"))
    print("data_info_file loaded successfully.")

    # `config` keeps the original units: the run folder and W&B get it.
    synthesizer = TableSynthesizer(
        model, domain_in_table_units(model_config, checkpoint['transformers_parameters']), data_info)
    if seed is not None:
        print(f"Seed of this run: {seed}")   # a failed run has no manifest
        if model not in run_seed.PRIVATE_MODELS and hasattr(synthesizer.model, 'set_seed'):
            synthesizer.model.set_seed(seed)   # for a model that uses the global generators
    recorder = Recorder()
    if hasattr(synthesizer.model, 'set_recorder'):
        synthesizer.model.set_recorder(recorder)

    outputs = {}
    try:
        with SystemMonitor(recorder, interval=monitor_interval, path=os.getcwd()):
            # Use the appropriate training data (DataFrame or DataLoader)
            synthesizer.fit(training_data)
            sampled_data = synthesizer.sample(n=N)
            # A run with fewer rows than N is not complete, so it gets no manifest (#82).
            if len(sampled_data) < N:
                raise ValueError(f"The model {model!r} returned {len(sampled_data)} rows, "
                                 f"but the config asks for N = {N}. The run has no manifest.")
    except BaseException:
        # Keep the metrics of a failed run. The run has no manifest, so it is incomplete.
        try:
            _write_metrics(run_dir, recorder, outputs)
        except Exception as exc:  # Do not hide the training error.
            print(f"Could not write the metrics of the failed run: {exc!r}", file=sys.stderr)
        if use_wandb:
            wandb_export.export(recorder, run_id, model, config, ok=False)
        raise

    # Convert sampled_data to DataFrame if needed
    column_names = []
    for col, param in checkpoint['transformers_parameters'].items():
        column_names += [col+surfix for surfix in param['transformed_surfixes']]

    if isinstance(sampled_data, torch.Tensor):
        sampled_data = sampled_data.detach().cpu().numpy()
        df_out = pd.DataFrame(sampled_data, columns=column_names)
    elif isinstance(sampled_data, pd.DataFrame):
        df_out = sampled_data
        # Ensure columns match if possible, otherwise use generated names
        if len(df_out.columns) == len(column_names):
            df_out.columns = column_names
    else:
         # Numpy array or other iterable
        df_out = pd.DataFrame(sampled_data, columns=column_names)

    print(f"Output shape: {df_out.shape}")
    _write_metrics(run_dir, recorder, outputs)
    samples_file = samples_name(len(df_out))
    synthetic_data = sample_file.to_bytes(df_out, output_format)
    config_copy = json.dumps(config, indent=2).encode("utf-8")
    for name, data, extra in ((samples_file, synthetic_data, {"rows": len(df_out)}),
                              ("config.json", config_copy, {})):
        uri = storage.join(run_dir, name)
        storage.write_bytes(uri, data)
        outputs[name] = _record(uri, data, **extra)

    # The manifest is written last: a run folder with a manifest is complete.
    manifest = {
        "run_id": run_id,
        "model": model,
        "n_rows": N,
        "seed": seed,
        "synthetic_data": samples_file,
        "source_filename": source,
        "model_version": sample_file.package_version(),
        "started_at": started_at,
        "finished_at": _now(),
        "storage": "local" if storage.is_local(output_path) else storage.scheme(output_path),
        "image": os.environ.get("STG_IMAGE"),
        "image_digest": os.environ.get("STG_IMAGE_DIGEST"),
        "inputs": inputs,
        "outputs": outputs,
    }
    storage.write_text(storage.join(run_dir, "manifest.json"), json.dumps(manifest, indent=2))
    if use_wandb:   # after the manifest: the run is complete, also if W&B has a problem
        wandb_export.export(recorder, run_id, model, config, ok=True)
    print(f"Synthetic data saved to {outputs[samples_file]['uri']}")
    print(f"Run folder: {run_dir}")

if __name__ == "__main__":
    main()
