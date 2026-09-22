"""TabSynFixedSynthesizer -- a corrected TabSyn wrapper.

The stock ``TabSynSynthesizer`` (in stg) pre-encodes every categorical column
to integer codes **before** calling ``create_dataset_with_metadata()``.  Because
that helper only sees numbers, it classifies all columns as numerical
(``cat_col_idx = []``).  The downstream VAE therefore treats categorical columns
as continuous, producing float garbage like ``workclass=3.0``.

This wrapper fixes the bug by:
1. Building the metadata JSON manually from DataFrame dtypes (correct
   ``num_col_idx`` / ``cat_col_idx``).
2. Saving the DataFrame to CSV with categorical columns as **strings** so that
   ``process_data()`` encodes them properly.
3. Storing the original category-to-code mapping and reverse-mapping generated
   data back to the original string labels after sampling.

All heavy lifting (VAE training, diffusion training, sampling) is delegated to
the TabSyn source code via the same subprocess-calling architecture used by the
original wrapper.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from stg.base import BaseSynthesizer

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The TabSyn source tree this runs is the one bundled in this package, next to this file.
# (In the LTM repo this wrapper located it by a relative path four levels up, which could
# resolve to a different copy on another machine.)
# ---------------------------------------------------------------------------
_TABSYN_SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_tabsyn_dir() -> str:
    """Return absolute path to the TabSyn source directory.

    Falls back to the stg package installation if the local clone is absent.
    """
    if os.path.isdir(_TABSYN_SRC_DIR):
        return os.path.abspath(_TABSYN_SRC_DIR)

    # Try to locate via the installed stg package
    try:
        import stg.TabSyn as _pkg
        pkg_dir = os.path.dirname(_pkg.__file__)
        if os.path.isdir(pkg_dir):
            return os.path.abspath(pkg_dir)
    except Exception:
        pass

    raise FileNotFoundError(
        "Cannot locate TabSyn source directory.  Tried:\n"
        f"  1. {_TABSYN_SRC_DIR}\n"
        "  2. stg.TabSyn package path"
    )


# ---------------------------------------------------------------------------
# Helper: infer task type from a DataFrame (reimplemented to avoid import)
# ---------------------------------------------------------------------------

def _infer_task_type(df: pd.DataFrame) -> str:
    """Infer task type from the last column.

    Returns one of ``"regression"``, ``"binclass"``, ``"multiclass"``.
    """
    last_col = df.iloc[:, -1]
    if pd.api.types.is_numeric_dtype(last_col):
        return "regression"
    n_unique = last_col.nunique(dropna=True)
    if n_unique <= 2:
        return "binclass"
    return "multiclass"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TabSynFixedSynthesizer(BaseSynthesizer):
    """TabSyn synthesizer with correct categorical-column handling.

    Drop-in replacement for ``TabSynSynthesizer`` that bypasses the broken
    categorical pre-encoding.  Supports the same public API:

    * ``train(df, batch_size=32)``
    * ``sample(n, return_dataframe=False)``
    * ``generate(n, condition=None)``
    * ``decode_samples(tensor_samples)``
    * ``cleanup()``
    * Context-manager protocol (``with ... as synth:``)
    """

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        data_info=None,
        dataset_name: Optional[str] = None,
        epochs: int = 1000,
        vae_epochs: Optional[int] = None,
        diffusion_epochs: Optional[int] = None,
        device=None,
        **kwargs,
    ):
        super().__init__(data_info=data_info, **kwargs)

        self.dataset_name = dataset_name or f"tabsyn_fixed_{id(self)}"
        self.epochs = epochs
        # Official TabSyn uses 4000 VAE + 10001 diffusion epochs.
        # If not explicitly set, use `epochs` for VAE and 2.5× for diffusion.
        self.vae_epochs = vae_epochs if vae_epochs is not None else epochs
        self.diffusion_epochs = (
            diffusion_epochs if diffusion_epochs is not None else max(epochs, int(epochs * 2.5))
        )
        self._requested_device = device

        # State populated during train()
        self.stored_data: Optional[pd.DataFrame] = None
        self.trained: bool = False

        # Column metadata
        self._original_columns: Optional[pd.Index] = None
        self._num_col_idx: List[int] = []
        self._cat_col_idx: List[int] = []
        self._target_col_idx: List[int] = []
        self._task_type: str = "binclass"

        # Category mapping  {col_name: {code_int: original_label, ...}}
        self._cat_inverse_maps: Dict[str, Dict[int, str]] = {}

        # Cleanup bookkeeping
        self._cleanup_dirs: List[str] = []
        self._cleanup_files: List[str] = []
        self._cleaned_up: bool = False

        # Fast-path flag (epochs <= 1 or single-column)
        self._bootstrap_sampling: bool = False

        # Resolved TabSyn source dir (lazily set on first use)
        self._tabsyn_dir: Optional[str] = None

    def run_receipts(self) -> dict:
        """The training budget that actually ran, for the caller's run metadata.

        Explicit ``vae_epochs`` / ``diffusion_epochs`` take precedence over ``epochs``, so a
        caller's ``epochs`` alone does not show what trained. Diffusion early-stops after 500
        epochs without improvement (official TabSyn), so its budget is an upper bound.
        """
        return {"tabsyn_vae_epochs": self.vae_epochs,
                "tabsyn_diffusion_epochs_max": self.diffusion_epochs,
                "tabsyn_diffusion_patience": 500,
                "tabsyn_fast_path": bool(self._bootstrap_sampling)}

    # ------------------------------------------------------------------ #
    # sklearn-style aliases
    # ------------------------------------------------------------------ #

    def fit(self, data, batch_size=32):
        """sklearn-style fit method."""
        self.train(data, batch_size=batch_size)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def train(self, train_data, batch_size=32):
        """Train VAE + diffusion model on *train_data* (must be a DataFrame)."""
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError(
                "TabSynFixedSynthesizer only supports DataFrame input, not DataLoader"
            )

        self.start_threading()
        self.set_seed(self._seed)

        self.stored_data = train_data.copy()
        self._original_columns = train_data.columns.copy()
        self._bootstrap_sampling = False

        print(f"[TabSynFixed] training on {len(self.stored_data)} samples", flush=True)

        # -------------------------------------------------------------- #
        # Fast paths
        # -------------------------------------------------------------- #
        if self.epochs <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            print(
                "[TabSynFixed] Fast path (epochs<=1): skipping VAE/diffusion training.",
                flush=True,
            )
            self.stop_threading()
            return

        if train_data.shape[1] <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            print(
                "[TabSynFixed] Single-column fast path: bootstrap sampling.",
                flush=True,
            )
            self.stop_threading()
            return

        # -------------------------------------------------------------- #
        # Resolve TabSyn source directory
        # -------------------------------------------------------------- #
        self._tabsyn_dir = _resolve_tabsyn_dir()

        original_dir = os.getcwd()
        _training_succeeded = False

        try:
            start_total = time.time()
            os.chdir(self._tabsyn_dir)
            print(
                f"[TabSynFixed] cwd={os.getcwd()}, dataset={self.dataset_name}",
                flush=True,
            )

            # ---------------------------------------------------------- #
            # Record artifact paths for cleanup
            # ---------------------------------------------------------- #
            tabsyn_abs = os.path.abspath(self._tabsyn_dir)
            self._cleanup_dirs = [
                os.path.join(tabsyn_abs, "data", self.dataset_name),
                os.path.join(tabsyn_abs, "synthetic", self.dataset_name),
                os.path.join(tabsyn_abs, "data", "TabSyn", "ckpt", self.dataset_name),
                os.path.join(tabsyn_abs, "tabsyn", "ckpt", self.dataset_name),
            ]
            self._cleanup_files = [
                os.path.join(tabsyn_abs, "data", "Info", f"{self.dataset_name}.json"),
            ]
            self._cleaned_up = False

            # ---------------------------------------------------------- #
            # 1. Build correct metadata & save data
            # ---------------------------------------------------------- #
            prep_start = time.time()
            print("[TabSynFixed] Preparing dataset and metadata...", flush=True)
            self._prepare_dataset(train_data, tabsyn_abs)
            print(
                f"[TabSynFixed] Dataset prep done in {time.time() - prep_start:.2f}s",
                flush=True,
            )

            # ---------------------------------------------------------- #
            # 2. Process data (train/test split, npy arrays, info.json)
            # ---------------------------------------------------------- #
            self._run_process_data()

            # ---------------------------------------------------------- #
            # 3. Train VAE
            # ---------------------------------------------------------- #
            vae_start = time.time()
            print("[TabSynFixed] Starting VAE training subprocess...", flush=True)
            self._run_subprocess(
                method="vae", mode="train", extra_args=["--epochs", str(self.vae_epochs)]
            )
            print(
                f"[TabSynFixed] VAE done in {time.time() - vae_start:.2f}s",
                flush=True,
            )

            # ---------------------------------------------------------- #
            # 4. Train diffusion
            # ---------------------------------------------------------- #
            diff_start = time.time()
            print("[TabSynFixed] Starting diffusion training subprocess...", flush=True)
            self._run_subprocess(
                method="tabsyn",
                mode="train",
                extra_args=["--epochs", str(self.diffusion_epochs)],
            )
            print(
                f"[TabSynFixed] Diffusion done in {time.time() - diff_start:.2f}s",
                flush=True,
            )

            self.trained = True
            _training_succeeded = True
            print(
                f"[TabSynFixed] Completed in {time.time() - start_total:.2f}s",
                flush=True,
            )

        except Exception as exc:
            print(f"[TabSynFixed] Training error: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"TabSynFixed training failed: {exc}") from exc

        finally:
            if not _training_succeeded:
                self.cleanup()
            os.chdir(original_dir)
            print(
                f"[TabSynFixed] Restored cwd to {os.getcwd()}", flush=True
            )

        self.stop_threading()

    # ------------------------------------------------------------------ #
    # _train stub (required by BaseSynthesizer but unused)
    # ------------------------------------------------------------------ #

    def _train(self, train_data):
        pass

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #

    def _generate(self, n_samples, condition=None):
        """Generate *n_samples* rows as a DataFrame."""
        if not self.trained:
            raise RuntimeError("Model must be trained before generating samples")

        # Fast path
        if self._bootstrap_sampling:
            if self.stored_data is None or len(self.stored_data) == 0:
                raise RuntimeError("No stored data for fast sampling")
            rs = self._seed if getattr(self, "_seed", None) is not None else 42
            return (
                self.stored_data.sample(n=n_samples, replace=True, random_state=rs)
                .reset_index(drop=True)
            )

        original_dir = os.getcwd()
        tmp_csv = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        )
        save_path = tmp_csv.name
        tmp_csv.close()

        try:
            os.chdir(self._tabsyn_dir)
            start_t = time.time()
            print(
                f"[TabSynFixed] Sampling {n_samples} rows, save_path={save_path}",
                flush=True,
            )

            self._run_subprocess(
                method="tabsyn",
                mode="sample",
                extra_args=["--save_path", save_path],
            )

            synthetic_df = pd.read_csv(save_path)
            print(
                f"[TabSynFixed] Raw CSV shape={synthetic_df.shape} loaded in "
                f"{time.time() - start_t:.2f}s",
                flush=True,
            )

            # Restore original column names
            if (
                self._original_columns is not None
                and synthetic_df.shape[1] == len(self._original_columns)
            ):
                synthetic_df.columns = self._original_columns

            # Reverse-map categorical codes back to original labels
            synthetic_df = self._reverse_map_categoricals(synthetic_df)

            # Trim / pad to requested size
            if len(synthetic_df) > n_samples:
                synthetic_df = synthetic_df.head(n_samples)
            elif len(synthetic_df) < n_samples:
                repeats = (n_samples + len(synthetic_df) - 1) // len(synthetic_df)
                synthetic_df = pd.concat(
                    [synthetic_df] * repeats, ignore_index=True
                ).head(n_samples)

        except Exception as exc:
            print(f"[TabSynFixed] Sampling error: {exc}", flush=True)
            raise RuntimeError(f"TabSynFixed sampling failed: {exc}") from exc

        finally:
            if os.path.exists(save_path):
                os.remove(save_path)
            os.chdir(original_dir)

        return synthetic_df

    # ------------------------------------------------------------------ #
    # sample / generate / decode_samples — public API
    # ------------------------------------------------------------------ #

    def sample(self, n=None, return_dataframe=False):
        """Generate synthetic samples."""
        if n is None:
            n = len(self.stored_data) if self.stored_data is not None else 100

        synthetic_df = self._generate(n)

        if return_dataframe:
            return synthetic_df

        encoded_df = self._encode_for_tensor(synthetic_df)
        arr = encoded_df.to_numpy(dtype=float, copy=False)
        return torch.tensor(arr, dtype=torch.float32)

    def generate(self, n_samples, condition=None):
        """Generate synthetic samples (returns tensor, stores DataFrame)."""
        synthetic_df = self._generate(n_samples)
        encoded_df = self._encode_for_tensor(synthetic_df)

        self._last_generated_df = synthetic_df
        self._last_generated_encoded_df = encoded_df

        arr = encoded_df.to_numpy(dtype=float, copy=False)
        return torch.tensor(arr, dtype=torch.float32)

    def decode_samples(self, tensor_samples):
        """Convert tensor back to DataFrame (uses cached decoded DF if possible)."""
        if (
            hasattr(self, "_last_generated_df")
            and self._last_generated_df.shape[0] == tensor_samples.shape[0]
        ):
            return self._last_generated_df

        if self.stored_data is not None:
            return pd.DataFrame(
                tensor_samples.numpy(), columns=self.stored_data.columns
            )
        return pd.DataFrame(tensor_samples.numpy())

    # ------------------------------------------------------------------ #
    # Cleanup lifecycle
    # ------------------------------------------------------------------ #

    def cleanup(self):
        """Remove all temporary artefacts.  Idempotent."""
        if self._cleaned_up:
            return

        for d in self._cleanup_dirs:
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)

        for f in self._cleanup_files:
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except OSError:
                pass

        # Remove empty parent directories up to (but not including) TabSyn root
        tabsyn_root = self._tabsyn_dir or _resolve_tabsyn_dir()
        candidates = set()
        for d in self._cleanup_dirs:
            parent = os.path.dirname(d)
            if parent:
                candidates.add(parent)
        for f in self._cleanup_files:
            parent = os.path.dirname(f)
            if parent:
                candidates.add(parent)

        for start in sorted(candidates, key=lambda p: p.count(os.sep), reverse=True):
            cur = start
            while cur and cur != tabsyn_root:
                try:
                    if os.path.isdir(cur) and not os.listdir(cur):
                        os.rmdir(cur)
                    else:
                        break
                except OSError:
                    break
                cur = os.path.dirname(cur)

        self._cleaned_up = True
        self.trained = False

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False

    # ================================================================== #
    #  PRIVATE HELPERS
    # ================================================================== #

    # ------------------------------------------------------------------ #
    # Dataset preparation — the core fix
    # ------------------------------------------------------------------ #

    def _prepare_dataset(self, df: pd.DataFrame, tabsyn_abs: str) -> None:
        """Build correct metadata and save data to the TabSyn data directory.

        Unlike the broken wrapper this does **not** pre-encode categoricals.
        Instead it:
        1. Classifies columns by dtype into num / cat / target.
        2. Writes the metadata JSON with the *correct* ``cat_col_idx``.
        3. Saves the CSV with categorical columns still as strings so that
           ``process_data()`` can encode them properly.
        4. Stores a reverse mapping so that we can recover original labels
           after sampling.
        """
        # --- infer task type from the raw DataFrame (before any encoding) ---
        self._task_type = _infer_task_type(df)

        # --- classify columns ------------------------------------------------
        target_col_idx = [df.shape[1] - 1]  # last column is target
        target_col_name = df.columns[-1]

        num_col_idx: List[int] = []
        cat_col_idx: List[int] = []

        for i, col in enumerate(df.columns):
            if i == target_col_idx[0]:
                continue  # handled separately
            if pd.api.types.is_numeric_dtype(df[col]):
                num_col_idx.append(i)
            else:
                cat_col_idx.append(i)

        # If the target is categorical and the task is classification, it is
        # included in cat processing by process_data; otherwise numerical.
        # We do NOT include the target in num_col_idx / cat_col_idx here;
        # TabSyn's pipeline keeps it in target_col_idx.

        self._num_col_idx = num_col_idx
        self._cat_col_idx = cat_col_idx
        self._target_col_idx = target_col_idx

        print(
            f"[TabSynFixed] num_col_idx={num_col_idx}, "
            f"cat_col_idx={cat_col_idx}, "
            f"target_col_idx={target_col_idx}, "
            f"task_type={self._task_type}",
            flush=True,
        )

        # --- store category inverse maps for post-generation decoding ---------
        self._cat_inverse_maps = {}
        all_cat_positions = list(cat_col_idx)
        if self._task_type != "regression":
            all_cat_positions.append(target_col_idx[0])

        for col_idx in all_cat_positions:
            col_name = df.columns[col_idx]
            if not pd.api.types.is_numeric_dtype(df[col_name]):
                unique_vals = sorted(df[col_name].dropna().unique(), key=str)
                # Store mapping from integer code -> original label
                self._cat_inverse_maps[col_name] = {
                    code: label for code, label in enumerate(unique_vals)
                }

        # --- create directory structure ---------------------------------------
        data_dir = os.path.join(tabsyn_abs, "data", self.dataset_name)
        info_dir = os.path.join(tabsyn_abs, "data", "Info")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(info_dir, exist_ok=True)

        # --- save CSV with original string categories -------------------------
        csv_path = os.path.join(data_dir, f"{self.dataset_name}.csv")
        df.to_csv(csv_path, index=False, header=True)

        # --- write metadata JSON ----------------------------------------------
        metadata = {
            "name": self.dataset_name,
            "task_type": self._task_type,
            "header": "infer",
            "column_names": None,
            "num_col_idx": num_col_idx,
            "cat_col_idx": cat_col_idx,
            "target_col_idx": target_col_idx,
            "file_type": "csv",
            "data_path": csv_path,
            "test_path": None,
        }

        json_path = os.path.join(info_dir, f"{self.dataset_name}.json")
        with open(json_path, "w") as fp:
            json.dump(metadata, fp, indent=4)

        print(
            f"[TabSynFixed] Metadata written to {json_path}",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # Run process_data via subprocess to avoid import side-effects
    # ------------------------------------------------------------------ #

    def _run_process_data(self) -> None:
        """Run ``process_dataset.py`` as a subprocess."""
        script = os.path.join(self._tabsyn_dir, "process_dataset.py")
        result = subprocess.run(
            [sys.executable, script, "--dataname", self.dataset_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.stdout:
            print(f"[TabSynFixed][process_data stdout]:\n{result.stdout}", flush=True)
        if result.stderr:
            print(f"[TabSynFixed][process_data stderr]:\n{result.stderr}", flush=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"process_data subprocess failed (rc={result.returncode})"
            )

    # ------------------------------------------------------------------ #
    # Generic subprocess runner for main.py
    # ------------------------------------------------------------------ #

    def _run_subprocess(
        self,
        method: str,
        mode: str,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        """Run TabSyn via our patched runner (fixes NaN on empty numericals)."""
        runner_py = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tabsyn_patched_runner.py",
        )
        cmd = [
            sys.executable,
            runner_py,
            "--dataname", self.dataset_name,
            "--method", method,
            "--mode", mode,
        ]
        if extra_args:
            cmd.extend(extra_args)

        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False
        )

        tag = f"{method}/{mode}"
        if result.stdout:
            print(f"[TabSynFixed][{tag} stdout]:\n{result.stdout}", flush=True)
        if result.stderr:
            print(f"[TabSynFixed][{tag} stderr]:\n{result.stderr}", flush=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"{tag} subprocess failed (rc={result.returncode})"
            )

    # ------------------------------------------------------------------ #
    # Reverse-map sampled categorical codes back to labels
    # ------------------------------------------------------------------ #

    def _reverse_map_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace integer category codes with the original string labels."""
        if not self._cat_inverse_maps:
            return df

        df = df.copy()
        for col_name, code_to_label in self._cat_inverse_maps.items():
            if col_name not in df.columns:
                continue

            col_values = df[col_name]

            # The sampled column may already contain the correct string labels
            # (TabSyn's recover_data can produce either strings or ints depending
            # on how process_data encoded).  Only remap if values look like codes.
            if pd.api.types.is_numeric_dtype(col_values):
                # Round floats to nearest int code, then map
                codes = col_values.round().astype(int)
                max_code = max(code_to_label.keys()) if code_to_label else 0
                codes = codes.clip(0, max_code)
                df[col_name] = codes.map(code_to_label)
                # Fill any unmapped codes with the most common label
                if df[col_name].isna().any():
                    fallback = code_to_label.get(0, list(code_to_label.values())[0])
                    df[col_name] = df[col_name].fillna(fallback)

        return df

    # ------------------------------------------------------------------ #
    # Encode DataFrame for tensor conversion
    # ------------------------------------------------------------------ #

    @staticmethod
    def _encode_for_tensor(df: pd.DataFrame) -> pd.DataFrame:
        """Encode non-numeric columns to integer codes for tensor conversion."""
        encoded = df.copy()
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                encoded[col] = pd.Categorical(df[col]).codes
        return encoded
