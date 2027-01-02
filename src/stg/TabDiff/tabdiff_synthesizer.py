"""
TabDiff synthesizer — wraps the official TabDiff repository.

Uses subprocess calls to the official TabDiff codebase for training and
sampling, following the same pattern as TabSynSynthesizer.

Official repo: https://github.com/MinkaiXu/TabDiff
Paper: Xu et al., "TabDiff: a Multi-Modal Diffusion Model for Tabular Data
       Generation" (ICLR 2025)
"""

from __future__ import annotations

import glob
import json
import logging
import os
import subprocess
import sys
import time
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from .. import model_file
from ..base import BaseSynthesizer
from ..label_codes import label_codes
from ..run_folder import RunFolderMixin
from .tabdiff_ref_utils import get_column_name_mapping

logger = logging.getLogger(__name__)

# Path to the cloned official repo, relative to this file
_REPO_DIRNAME = "TabDiff_repo"


class TabDiffSynthesizer(RunFolderMixin, BaseSynthesizer):
    """
    Wrapper around the official TabDiff repository using subprocess calls.

    Training creates temporary files (preprocessed data, checkpoints, results)
    in a temporary folder of its own. Call ``cleanup()`` when done, or
    use the instance as a context manager::

        with TabDiffSynthesizer(epochs=8000) as synth:
            synth.train(df)
            synthetic = synth.sample(1000, return_dataframe=True)
        # all temp files removed automatically

    Public training-budget semantics:
      - ``epochs`` is the number of training epochs.
      - ``num_diffusion_steps`` is the diffusion-time discretization, not the
        number of optimizer updates.
      - ``steps`` is accepted as a deprecated alias for ``epochs`` because the
        official TabDiff TOML historically used ``train.main.steps`` for an
        epoch count.

    Seed:
      - ``random_state`` is the seed for training and sampling. If it is not
        set, ``seed`` is used. If neither is set, the seed is 0.
      - Each ``sample(n)`` call starts from this seed, so a second call with the
        same ``n`` gives the same rows. For other rows, sample more rows at once.
    """

    def __init__(
        self,
        data_info=None,
        target_column: Optional[str] = None,
        # TabDiff hyperparameters (map to TOML config)
        epochs: int = 8000,
        batch_size: int = 4096,
        learning_rate: float = 1e-3,
        num_diffusion_steps: int = 50,
        # Reproducibility
        random_state: Optional[int] = None,
        dataset_name: Optional[str] = None,
        # Legacy compat (accepted but ignored by subprocess path)
        hidden_dims: tuple = (256, 256, 256),
        time_emb_dim: int = 128,
        noise_scale: float = 0.05,
        patience: int = 20,
        min_epochs: int = 10,
        weight_decay: float = 1e-5,
        covariance_regularization: float = 1e-5,
        **kwargs,
    ):
        deprecated_steps = kwargs.pop("steps", None)
        if deprecated_steps is not None:
            if epochs != 8000 and epochs != deprecated_steps:
                raise ValueError(
                    "TabDiffSynthesizer accepts either `epochs` or the deprecated "
                    "`steps` alias, but not conflicting values for both."
                )
            warnings.warn(
                "`steps` is a deprecated alias for TabDiff training epochs. "
                "Use `epochs=` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            epochs = deprecated_steps

        super().__init__(data_info=data_info, epochs=epochs, **kwargs)
        self.target_column = target_column

        # TabDiff config (maps to TOML)
        self.num_diffusion_steps = num_diffusion_steps
        self.hidden_dims = hidden_dims  # kept for backward compat
        self.time_emb_dim = time_emb_dim  # kept for backward compat
        self._epochs = epochs
        self._batch_size = batch_size
        self._lr = learning_rate
        self._ckpt_used = None   # set by _generate; reported by run_receipts()

        # Reproducibility
        self.random_state = random_state if random_state is not None else self._seed

        # Dataset identity
        self.dataset_name = dataset_name or f"tabdiff_{id(self)}"

        # State
        self.stored_data: Optional[pd.DataFrame] = None   # only if the samples are copies of rows
        self._n_rows: Optional[int] = None
        self.original_dtypes: Optional[pd.Series] = None
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self._column_order: Optional[List[str]] = None
        self.trained = False
        self._bootstrap_sampling = False

        # The TOML config of this run (set by _patch_toml_config)
        self._task_config_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Repo management
    # ------------------------------------------------------------------

    # The sample-CSV recovery below used to be monkeypatched in by the LTM repo
    # (baseline/synthesizers.py), which checks this flag and skips its own patch.
    _ltm_csv_patch = True

    def _get_repo_dir(self) -> str:
        """Return absolute path to the cloned TabDiff repo."""
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), _REPO_DIRNAME)

    def _check_repo_available(self):
        """Raise RuntimeError if the official repo is not cloned."""
        repo_dir = self._get_repo_dir()
        main_py = os.path.join(repo_dir, "main.py")
        if not os.path.isfile(main_py):
            raise RuntimeError(
                f"Official TabDiff repository not found at {repo_dir}. "
                f"Please clone it:\n"
                f"  cd {os.path.dirname(os.path.abspath(__file__))}\n"
                f"  git clone https://github.com/MinkaiXu/TabDiff.git {_REPO_DIRNAME}"
            )

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _prepare_data(self, df: pd.DataFrame):
        """Convert DataFrame into the directory structure expected by TabDiff, in the run folder.

        Creates:
          - data/{name}/{name}.csv
          - data/{name}/X_num_train.npy, X_cat_train.npy, y_train.npy
          - data/{name}/X_num_test.npy, X_cat_test.npy, y_test.npy
          - data/{name}/train.csv, test.csv
          - data/{name}/info.json
          - data/Info/{name}.json
          - synthetic/{name}/real.csv, test.csv
        """
        data_dir = self._in_run_dir("data", self.dataset_name)
        info_dir = self._in_run_dir("data", "Info")
        synth_dir = self._in_run_dir("synthetic", self.dataset_name)
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(info_dir, exist_ok=True)
        os.makedirs(synth_dir, exist_ok=True)

        column_names = list(df.columns)

        # Classify columns. Categories go in as text tokens, so the files keep them as categories (#87).
        df = self._categories_to_tokens(df, self.categorical_cols)
        cat_col_idx = [i for i, col in enumerate(column_names) if col in self.categorical_cols]
        num_col_idx = [i for i, col in enumerate(column_names) if col not in self.categorical_cols]

        # Target column: user-specified or last column
        if self.target_column and self.target_column in column_names:
            target_idx = column_names.index(self.target_column)
        else:
            target_idx = len(column_names) - 1
        target_col_idx = [target_idx]

        # Remove target from num/cat lists
        if target_idx in num_col_idx:
            num_col_idx.remove(target_idx)
        if target_idx in cat_col_idx:
            cat_col_idx.remove(target_idx)

        # Infer task type
        target_col = column_names[target_idx]
        if pd.api.types.is_numeric_dtype(df[target_col]):
            n_unique = df[target_col].nunique()
            if n_unique <= 20:
                task_type = "binclass" if n_unique <= 2 else "multiclass"
            else:
                task_type = "regression"
        else:
            n_unique = df[target_col].nunique()
            task_type = "binclass" if n_unique <= 2 else "multiclass"

        # Column mappings
        idx_mapping, inverse_idx_mapping, idx_name_mapping = get_column_name_mapping(
            df, num_col_idx, cat_col_idx, target_col_idx, np.array(column_names)
        )

        # Save raw CSV
        df.to_csv(os.path.join(data_dir, f"{self.dataset_name}.csv"), index=False)

        # Train/test split (90/10)
        n_train = max(int(len(df) * 0.9), len(df) - 1)
        train_df = df.iloc[:n_train].copy()
        test_df = df.iloc[n_train:].copy()
        if len(test_df) == 0:
            test_df = df.iloc[-1:].copy()

        # Reorder columns: num, cat, target (TabDiff expects this order)
        num_columns = [column_names[i] for i in num_col_idx]
        cat_columns = [column_names[i] for i in cat_col_idx]
        target_columns = [column_names[i] for i in target_col_idx]

        # Integer column detection
        int_columns = []
        int_col_idx = []
        int_col_idx_wrt_num = []
        name_idx_mapping = {v: k for k, v in idx_name_mapping.items()}
        for i, cidx in enumerate(num_col_idx):
            col = column_names[cidx]
            if (df[col].dropna() % 1 == 0).all():
                int_columns.append(col)
                int_col_idx.append(name_idx_mapping.get(col, cidx))
                int_col_idx_wrt_num.append(i)

        # Save .npy files
        if num_columns:
            X_num_train = train_df[num_columns].to_numpy().astype(np.float32)
            X_num_test = test_df[num_columns].to_numpy().astype(np.float32)
        else:
            X_num_train = np.empty((len(train_df), 0), dtype=np.float32)
            X_num_test = np.empty((len(test_df), 0), dtype=np.float32)

        if cat_columns:
            X_cat_train = train_df[cat_columns].to_numpy()
            X_cat_test = test_df[cat_columns].to_numpy()
        else:
            X_cat_train = np.empty((len(train_df), 0), dtype=str)
            X_cat_test = np.empty((len(test_df), 0), dtype=str)

        y_train = train_df[target_columns].to_numpy()
        y_test = test_df[target_columns].to_numpy()

        np.save(os.path.join(data_dir, "X_num_train.npy"), X_num_train)
        np.save(os.path.join(data_dir, "X_cat_train.npy"), X_cat_train)
        np.save(os.path.join(data_dir, "y_train.npy"), y_train)
        np.save(os.path.join(data_dir, "X_num_test.npy"), X_num_test)
        np.save(os.path.join(data_dir, "X_cat_test.npy"), X_cat_test)
        np.save(os.path.join(data_dir, "y_test.npy"), y_test)

        # Rename columns to idx_name_mapping for TabDiff
        train_renamed = train_df.copy()
        test_renamed = test_df.copy()
        train_renamed.columns = range(len(train_renamed.columns))
        test_renamed.columns = range(len(test_renamed.columns))
        train_renamed.rename(columns=idx_name_mapping, inplace=True)
        test_renamed.rename(columns=idx_name_mapping, inplace=True)

        train_renamed.to_csv(os.path.join(data_dir, "train.csv"), index=False)
        test_renamed.to_csv(os.path.join(data_dir, "test.csv"), index=False)

        # synthetic/ directory
        train_renamed.to_csv(os.path.join(synth_dir, "real.csv"), index=False)
        test_renamed.to_csv(os.path.join(synth_dir, "test.csv"), index=False)

        # Build metadata
        metadata = {"columns": {}}
        for i in num_col_idx:
            metadata["columns"][i] = {"sdtype": "numerical", "computer_representation": "Float"}
        for i in cat_col_idx:
            metadata["columns"][i] = {"sdtype": "categorical"}
        for i in target_col_idx:
            if task_type == "regression":
                metadata["columns"][i] = {"sdtype": "numerical", "computer_representation": "Float"}
            else:
                metadata["columns"][i] = {"sdtype": "categorical"}

        # Build info.json
        info = {
            "name": self.dataset_name,
            "task_type": task_type,
            "header": "infer",
            "column_names": column_names,
            "num_col_idx": num_col_idx,
            "cat_col_idx": cat_col_idx,
            "target_col_idx": target_col_idx,
            "file_type": "csv",
            "data_path": f"data/{self.dataset_name}/{self.dataset_name}.csv",
            "test_path": "",
            "val_path": "",
            "train_num": len(train_df),
            "test_num": len(test_df),
            "val_num": 0,
            "idx_mapping": {str(k): v for k, v in idx_mapping.items()},
            "inverse_idx_mapping": {str(k): v for k, v in inverse_idx_mapping.items()},
            "idx_name_mapping": {str(k): v for k, v in idx_name_mapping.items()},
            "int_col_idx": int_col_idx,
            "int_columns": int_columns,
            "int_col_idx_wrt_num": int_col_idx_wrt_num,
            "metadata": metadata,
        }

        # Write info to both locations
        with open(os.path.join(data_dir, "info.json"), "w") as f:
            json.dump(info, f, indent=4)
        with open(os.path.join(info_dir, f"{self.dataset_name}.json"), "w") as f:
            json.dump(info, f, indent=4)

    # ------------------------------------------------------------------
    # TOML config patching
    # ------------------------------------------------------------------

    def run_receipts(self) -> dict:
        """The training budget that ran and the checkpoint sampled from, for the run metadata.

        Checkpoints are tracked from epoch ``epochs // 2`` on (vendored trainer), so the sampled
        checkpoint's epoch shows where in the second half of training the best loss was reached.
        """
        import re as _re
        m = _re.search(r"_(\d+)\.pt$", self._ckpt_used or "")
        return {"tabdiff_epochs": self._epochs,
                "tabdiff_batch_size": self._batch_size,
                "tabdiff_lr": self._lr,
                "tabdiff_best_ckpt_after_epoch": self._epochs // 2,
                "tabdiff_ckpt_used": self._ckpt_used,
                "tabdiff_ckpt_epoch": int(m.group(1)) if m else None}

    def _patch_toml_config(self):
        """Write the TOML config of this run.

        Reads the canonical upstream TOML, applies our hyperparameter overrides,
        and writes the result to the run folder. The TabDiff subprocess
        is then invoked with --config_path pointing at this file.
        """
        try:
            import tomli
            import tomli_w
        except ImportError:
            logger.warning(
                "tomli/tomli_w not installed; TabDiff uses its own config file, "
                "and not the epochs, batch size and learning rate of this model"
            )
            return

        repo_dir = self._get_repo_dir()
        canonical_toml = os.path.join(repo_dir, "tabdiff", "configs", "tabdiff_configs.toml")
        if not os.path.isfile(canonical_toml):
            return

        with open(canonical_toml, "rb") as f:
            config = tomli.load(f)

        # Patch values
        if "train" not in config:
            config["train"] = {}
        if "main" not in config["train"]:
            config["train"]["main"] = {}
        config["train"]["main"]["epochs"] = self._epochs
        # Keep the misleading upstream key for compatibility with older local
        # TabDiff clones that still read `train.main.steps` as an epoch count.
        config["train"]["main"]["steps"] = self._epochs
        config["train"]["main"]["batch_size"] = self._batch_size
        config["train"]["main"]["lr"] = self._lr

        if "diffusion_params" not in config:
            config["diffusion_params"] = {}
        config["diffusion_params"]["num_timesteps"] = self.num_diffusion_steps

        self._task_config_path = self._in_run_dir("tabdiff_configs.toml")
        with open(self._task_config_path, "wb") as f:
            tomli_w.dump(config, f)

    # ------------------------------------------------------------------
    # Subprocess execution
    # ------------------------------------------------------------------

    def set_seed(self, seed=None):
        """Training and sampling start from self.random_state, so a new seed must replace it."""
        super().set_seed(seed)
        if seed is not None:
            self.random_state = seed

    def _subprocess_seed(self) -> str:
        """The seed for the training and sampling subprocesses. They do not see set_seed() (#110)."""
        return str(int(self.random_state)) if self.random_state is not None else "0"

    def _run_subprocess(self, args: list, description: str, env=None):
        """Run a subprocess in the run folder. The TabDiff code uses paths relative to it."""
        logger.info("[TabDiff][%s] Running: %s", description, " ".join(args))

        result = subprocess.run(
            args,
            cwd=self._run_dir,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

        if result.stdout:
            logger.info("[TabDiff][%s stdout]:\n%s", description, result.stdout[-2000:])
        if result.stderr:
            logger.info("[TabDiff][%s stderr]:\n%s", description, result.stderr[-2000:])

        if result.returncode != 0:
            raise RuntimeError(
                f"TabDiff {description} subprocess failed (exit code {result.returncode}).\n"
                f"stderr: {result.stderr[-1000:]}"
            )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, data):
        self.train(data)

    def train(self, train_data, batch_size=None):
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("TabDiffSynthesizer only supports DataFrame input, not DataLoader")

        self.start_threading()
        self.set_seed(self.random_state)

        self.stored_data = None
        self._n_rows = len(train_data)
        self.original_dtypes = train_data.dtypes
        self._column_order = list(train_data.columns)
        self._bootstrap_sampling = False

        # Classify columns
        self.categorical_cols = self._find_categorical_columns(train_data)
        self.numeric_cols = [c for c in train_data.columns if c not in self.categorical_cols]

        # `batch_size` here is the generic DataLoader size every stg caller passes
        # (TableSynthesizer.fit defaults it to 32); it must not replace TabDiff's training batch
        # size, which comes from the constructor (default 4096, upstream TabDiff's own value).
        # Letting it through trained every run at batch 32: 128x the optimizer steps per epoch on
        # large tables and not upstream's configuration.
        if batch_size is not None and batch_size != self._batch_size:
            logger.info("[TabDiff][train] ignoring DataLoader batch_size=%s; training batch_size=%s "
                        "(set it via the constructor)", batch_size, self._batch_size)

        # Fast path for tests
        if self._epochs <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            self.stored_data = train_data.copy()
            self._warn_copied_rows("epochs is 1 or less")
            self.stop_threading()
            return

        if train_data.shape[1] <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            self.stored_data = train_data.copy()
            self._warn_copied_rows("the table has one column")
            self.stop_threading()
            return

        self._check_repo_available()

        repo_abs = self._get_repo_dir()

        _training_succeeded = False
        try:
            start = time.time()

            # Prepare data files
            self._new_run_dir()
            logger.info("[TabDiff][train] Preparing dataset...")
            self._prepare_data(train_data)

            # Patch TOML config
            self._patch_toml_config()

            # Run training subprocess
            logger.info("[TabDiff][train] Starting training subprocess...")
            cmd = [
                sys.executable,
                os.path.join(repo_abs, "main.py"),
                "--dataname", self.dataset_name,
                "--mode", "train",
                "--no_wandb",
                "--deterministic",
                "--seed", self._subprocess_seed(),
            ]
            if self._task_config_path:
                cmd.extend(["--config_path", self._task_config_path])
            # The epoch rows of the subprocess go to the recorder (#60), also if it fails.
            with self.child_metrics() as env:
                self._run_subprocess(cmd, "train", env=env)

            self.trained = True
            _training_succeeded = True
            logger.info("[TabDiff][train] Completed in %.2fs", time.time() - start)

        except Exception as e:
            logger.error("TabDiff training error: %s", e)
            raise RuntimeError(f"TabDiff training failed: {e}") from e

        finally:
            if not _training_succeeded:
                self.cleanup()
        self.stop_threading()   # not after a failure: it reports "Training completed!"

    def _train(self, train_data):
        pass  # not used — train() overrides entirely

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @staticmethod
    def _warn_copied_rows(reason):
        logger.warning("TabDiff did not train a model (%s). Its samples are copies of real training rows, "
                       "so do not use them as synthetic data.", reason)

    def _checkpoint_dir(self) -> str:
        return self._in_run_dir("tabdiff", "ckpt", self.dataset_name, "learnable_schedule")

    def _find_checkpoint(self) -> Optional[str]:
        """The best checkpoint of the training (the EMA weights, if there are any), or None."""
        if not self._run_dir:
            return None
        for pattern in ("best_ema_model_*.pt", "best_model_*.pt"):
            candidates = glob.glob(os.path.join(glob.escape(self._checkpoint_dir()), pattern))
            if candidates:
                return max(candidates, key=os.path.getmtime)
        return None

    def _generate(self, n_samples: int, condition=None) -> pd.DataFrame:
        if not self.trained:
            raise RuntimeError("Model must be trained before generating samples")

        # Fast path: bootstrap from stored data
        if self._bootstrap_sampling:
            if self.stored_data is None or len(self.stored_data) == 0:
                raise RuntimeError("No stored data for bootstrap sampling")
            self._warn_copied_rows("epochs was 1 or less, or the table has one column")
            rs = self.random_state if self.random_state is not None else 42
            synthetic_df = self.stored_data.sample(
                n=n_samples, replace=True, random_state=rs
            ).reset_index(drop=True)
            if condition and isinstance(condition, dict):
                for col, val in condition.items():
                    if col in synthetic_df.columns:
                        synthetic_df[col] = val
            return synthetic_df

        self._check_repo_available()
        repo_abs = self._get_repo_dir()

        # Find the best checkpoint from training
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            raise RuntimeError(
                f"No checkpoint found in {self._checkpoint_dir()}. "
                f"Training may not have run long enough to save a checkpoint."
            )

        self._ckpt_used = os.path.basename(checkpoint)

        # Run sampling subprocess
        cmd = [
            sys.executable,
            os.path.join(repo_abs, "main.py"),
            "--dataname", self.dataset_name,
            "--mode", "test",
            "--no_wandb",
            # Seed sampling the same way as training, so equal seeds give equal samples
            "--deterministic",
            "--seed", self._subprocess_seed(),
            # Save the samples only; upstream's metric suite and density plots
            # took about 40 s for each sample() call and their results are not used
            "--no_eval",
            # Relative: main.py replaces "ckpt" in this path, which can also be in the name of the run folder
            "--ckpt_path", os.path.relpath(checkpoint, self._run_dir),
            "--num_samples_to_generate", str(n_samples),
        ]
        if self._task_config_path:
            cmd.extend(["--config_path", self._task_config_path])
        self._run_subprocess(cmd, "sample")

        # Find output CSV — glob for samples*.csv under tabdiff/result/{dataset}/.
        result_dir = self._in_run_dir("tabdiff", "result", self.dataset_name)
        csv_candidates = sorted(
            glob.glob(os.path.join(result_dir, "**", "*.csv"), recursive=True),
            key=os.path.getmtime,
            reverse=True,
        )

        if not csv_candidates:
            raise RuntimeError(
                f"No output CSV found under {result_dir} after sampling. "
                f"Check TabDiff subprocess logs."
            )

        synthetic_df = pd.read_csv(csv_candidates[0])
        logger.info("[TabDiff][sample] Read %d rows from %s", len(synthetic_df), csv_candidates[0])

        # Official TabDiff writes the generated rows (samples*.csv) and SDMetrics detail tables
        # (columns such as "Metric", "Score") under the same result tree, so the newest CSV can
        # be a metrics table. That wrote metric tables as "samples" for two TabStruct tables.
        if not self._is_valid_sample_frame(synthetic_df):
            synthetic_df = self._recover_sample_frame(result_dir)

        # Restore original column names
        if self._column_order is not None and synthetic_df.shape[1] == len(self._column_order):
            synthetic_df.columns = self._column_order
            synthetic_df = self._tokens_to_categories(synthetic_df)

        # Trim/pad to requested size
        if len(synthetic_df) > n_samples:
            synthetic_df = synthetic_df.head(n_samples)
        elif len(synthetic_df) < n_samples:
            repeats = (n_samples + len(synthetic_df) - 1) // len(synthetic_df)
            synthetic_df = pd.concat([synthetic_df] * repeats, ignore_index=True)
            synthetic_df = synthetic_df.head(n_samples)

        # Apply conditions
        if condition and isinstance(condition, dict):
            for col, val in condition.items():
                if col in synthetic_df.columns:
                    synthetic_df[col] = val

        return synthetic_df

    # Columns of the SDMetrics detail tables TabDiff saves next to its samples.
    _METRIC_TABLE_COLUMNS = {"Metric", "Score", "Column 1", "Column 2"}

    def _is_valid_sample_frame(self, df: pd.DataFrame) -> bool:
        """A generated-sample table: the training schema's width, and not a metrics table."""
        if self._column_order is None:
            return True
        if df.shape[1] != len(self._column_order):
            return False
        return not self._METRIC_TABLE_COLUMNS.intersection(set(map(str, df.columns)))

    def _recover_sample_frame(self, result_dir: str) -> pd.DataFrame:
        """Newest samples.csv / samples_*.csv under ``result_dir`` that is a valid sample table."""
        if self._column_order is None:
            raise RuntimeError("TabDiff returned a non-sample CSV and no stored schema is available")
        candidates = []
        for pattern in ("samples.csv", "samples_*.csv"):
            candidates.extend(glob.glob(os.path.join(result_dir, "**", pattern), recursive=True))
        for path in sorted(set(candidates), key=os.path.getmtime, reverse=True):
            try:
                candidate = pd.read_csv(path)
            except Exception:
                continue
            if self._is_valid_sample_frame(candidate):
                logger.info("[TabDiff][sample] Recovered generated samples from %s", path)
                return candidate
        raise RuntimeError(
            "TabDiff sampling completed, but no generated sample CSV with the expected "
            f"{len(self._column_order)} columns was found under {result_dir}"
        )

    def _encode_for_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        encoded_df = df.copy()
        for col in encoded_df.columns:
            if not pd.api.types.is_numeric_dtype(encoded_df[col]):
                if col in getattr(self, "_token_columns", {}):
                    training = pd.Series(self._token_columns[col][0])
                else:   # the samples are copies of rows
                    training = self.stored_data[col]
                encoded_df[col] = label_codes(encoded_df[col], training)
        return encoded_df

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            n = self._n_rows if self._n_rows is not None else 100

        synthetic_df = self._generate(int(n))
        if return_dataframe:
            return synthetic_df

        encoded_df = self._encode_for_tensor(synthetic_df)
        return torch.tensor(
            encoded_df.to_numpy(dtype=float, copy=False), dtype=torch.float32
        )

    def generate(self, n_samples, condition=None):
        synthetic_df = self._generate(int(n_samples), condition=condition)
        synthetic_encoded_df = self._encode_for_tensor(synthetic_df)
        self._last_generated_df = synthetic_df
        self._last_generated_encoded_df = synthetic_encoded_df
        return torch.tensor(
            synthetic_encoded_df.to_numpy(dtype=float, copy=False),
            dtype=torch.float32,
        )

    def decode_samples(self, tensor_samples):
        if (
            hasattr(self, "_last_generated_df")
            and self._last_generated_df is not None
            and self._last_generated_df.shape[0] == tensor_samples.shape[0]
        ):
            return self._last_generated_df

        if self._column_order is not None:
            return pd.DataFrame(tensor_samples.numpy(), columns=self._column_order)
        return pd.DataFrame(tensor_samples.numpy())

    # ------------------------------------------------------------------
    # Editing / Finetuning
    # ------------------------------------------------------------------

    def edit(self, x_row_df, intervention: dict, meta=None, n_samples=1):
        condition: Dict[str, object] = {}
        if isinstance(x_row_df, pd.DataFrame) and not x_row_df.empty:
            row = x_row_df.iloc[0]
            for col in x_row_df.columns:
                value = row[col]
                if pd.notna(value):
                    condition[col] = value

        if intervention:
            condition.update(intervention)

        return self._generate(n_samples=int(n_samples), condition=condition)

    def finetune(self, df_adapt, meta=None):
        self.train(df_adapt)
        return self

    def tta(self, df_adapt, meta=None):
        return self

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    # What sampling reads next to the checkpoint: the settings, and the conversion of the values.
    _SAMPLING_FILES = ("config.pkl", "transforms.pkl")

    def _info_path(self) -> str:
        return self._in_run_dir("data", self.dataset_name, "info.json")

    def _read_files(self) -> Dict[str, torch.Tensor]:
        """The files that sampling needs. None of them holds the training rows."""
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            raise RuntimeError("This TabDiff model has no trained weights to save. Its files were deleted "
                               "(cleanup), or the training did not write a checkpoint.")
        folder = os.path.dirname(checkpoint)
        files = {}
        for path in (checkpoint, *(os.path.join(folder, name) for name in self._SAMPLING_FILES), self._info_path()):
            files[os.path.basename(path)] = model_file.read_part(path)   # sampling reads the epoch from the name
        return files

    def _write_files(self, files: Dict[str, torch.Tensor]):
        for name, content in files.items():
            name = os.path.basename(name)
            path = self._info_path() if name == "info.json" else os.path.join(self._checkpoint_dir(), name)
            model_file.write_part(content, path)

    def _rows_in_saved_model(self):
        if self._bootstrap_sampling and self.stored_data is not None:
            return "the full training table, because its samples are copies of the rows"

    def get_state(self):
        files = None
        if self._bootstrap_sampling:
            self._warn_saved_rows()
        elif self._column_order is not None:
            files = self._read_files()
        return {
            "files": files,
            "dataset_name": self.dataset_name,
            "stored_data": self.stored_data,
            "n_rows": self._n_rows,
            "token_columns": self._token_columns if files else {},
            "original_dtypes": self.original_dtypes,
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "column_order": self._column_order,
            "target_column": self.target_column,
            "epochs": self._epochs,
            "num_diffusion_steps": self.num_diffusion_steps,
            "hidden_dims": self.hidden_dims,
            "time_emb_dim": self.time_emb_dim,
            "_bootstrap_sampling": self._bootstrap_sampling,
        }

    def load_state(self, checkpoint):
        state = model_file.load(checkpoint)
        copies_rows = state.get("_bootstrap_sampling", False)
        files, table = state.get("files"), state["stored_data"]
        if table is not None and not copies_rows:
            raise ValueError("This TabDiff file is from an old version, and cannot be loaded. It contains the "
                             "full training table, so do not share it. Train again, and delete the file.")
        self.cleanup()   # the files of an earlier training of this object
        self._task_config_path = None   # sampling uses the config that is saved with the weights
        self.dataset_name = state["dataset_name"]
        self.stored_data = table
        self._n_rows = len(table) if table is not None else state.get("n_rows")
        self._token_columns = state.get("token_columns", {})
        self.original_dtypes = state["original_dtypes"]
        self.numeric_cols = state["numeric_cols"]
        self.categorical_cols = state["categorical_cols"]
        self._column_order = state.get("column_order")
        self.target_column = state.get("target_column")
        self._bootstrap_sampling = copies_rows
        if not copies_rows and not files:
            return   # the state of a model without a training

        if files:
            self._check_repo_available()
            self._new_run_dir()
            self._write_files(files)
        self.trained = True
        self.model_loaded = True
