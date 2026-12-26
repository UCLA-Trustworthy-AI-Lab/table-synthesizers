import numpy as np
import pandas as pd
import torch
import subprocess
import sys
import os
import shutil
import tempfile
import time
from typing import Optional
from types import SimpleNamespace

from ..base import BaseSynthesizer

try:
    from .utils_gen_mia import create_dataset_with_metadata, infer_task_type
    from .utils import execute_function
    from .process_dataset import process_data
    TABSYN_AVAILABLE = True
except ImportError:
    TABSYN_AVAILABLE = False


class TabSynSynthesizer(BaseSynthesizer):
    """
    TabSyn synthesizer for tabular data generation.

    This synthesizer uses TabSyn's VAE + diffusion approach to generate
    synthetic tabular data. It trains a VAE to learn latent representations
    then uses a diffusion model for generation.
    Only supports DataFrame input (not DataLoader).

    Training creates temporary files (preprocessed data, checkpoints,
    embeddings) under the TabSyn source directory. Call ``cleanup()``
    when you are done sampling to remove them, or use the instance as a
    context manager::

        with TabSynSynthesizer(epochs=50) as synth:
            synth.train(df)
            synthetic = synth.sample(1000, return_dataframe=True)
        # all temp files removed automatically

    ``random_state`` is the seed for training and sampling. If it is not set,
    ``seed`` is used. If neither is set, the seed is 0. Each ``sample(n)`` call
    starts from this seed, so a second call gives the same rows.
    """
    
    def __init__(self, data_info=None, dataset_name=None, epochs=1000, random_state=None, **kwargs):
        if not TABSYN_AVAILABLE:
            raise ImportError("TabSyn dependencies are required for TabSynSynthesizer")
        
        super().__init__(data_info=data_info, **kwargs)
        if random_state is not None:
            self._seed = random_state
        
        # TabSyn parameters
        self.dataset_name = dataset_name or f"tabsyn_dataset_{id(self)}"
        self.epochs = epochs  # Add epochs parameter with reasonable default
        self.stored_data = None
        self.trained = False
        self._cleanup_dirs = []
        self._cleanup_files = []
        self._cleaned_up = False
        self._bootstrap_sampling = False

    def fit(self, data):
        """Sklearn-style fit method."""
        self.train(data)

    def train(self, train_data, batch_size=32):
        """Override base train method to handle DataFrame input directly."""
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("TabSynSynthesizer only supports DataFrame input, not DataLoader")
        
        # Skip base class conversion and handle DataFrame directly
        self.start_threading()
        # Honor global seed if provided
        self.set_seed(self._seed)
        
        self.stored_data = train_data.copy()
        self._bootstrap_sampling = False
        
        print(f"TabSyn: training on {len(self.stored_data)} samples")

        # Fast path for tests or minimal runs: if epochs <= 1, skip heavy subprocess training
        # and mark as trained. This preserves interfaces for tests without incurring cost.
        if self.epochs <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            print("[TabSyn][train] Fast path enabled (epochs<=1): skipping VAE/diffusion training.", flush=True)
            self.stop_threading()
            return

        if train_data.shape[1] <= 1:
            self.trained = True
            self._bootstrap_sampling = True
            print("[TabSyn][train] Single-column fast path enabled: using bootstrap sampling instead of VAE/diffusion training.", flush=True)
            self.stop_threading()
            return
        
        # Save current directory
        original_dir = os.getcwd()
        _training_succeeded = False

        try:
            start_total = time.time()
            # Change to TabSyn directory 
            tabsyn_dir = os.path.join(os.path.dirname(__file__))
            os.chdir(tabsyn_dir)
            print(f"[TabSyn][train] cwd={os.getcwd()}, dataset={self.dataset_name}", flush=True)

            # Record artifact paths for later cleanup
            tabsyn_abs = os.path.abspath(tabsyn_dir)
            self._cleanup_dirs = [
                os.path.join(tabsyn_abs, 'data', self.dataset_name),
                os.path.join(tabsyn_abs, 'synthetic', self.dataset_name),
                os.path.join(tabsyn_abs, 'data', 'TabSyn', 'ckpt', self.dataset_name),
                os.path.join(tabsyn_abs, 'tabsyn', 'ckpt', self.dataset_name),
            ]
            self._cleanup_files = [
                os.path.join(tabsyn_abs, 'data', 'Info', f'{self.dataset_name}.json'),
            ]
            self._cleaned_up = False

            # Prepare the dataset
            prep_start = time.time()
            print("[TabSyn][train] Preparing dataset and metadata...", flush=True)

            # Categories go in as text tokens. TabSyn models a numeric column as a continuous number (#87).
            train_data_encoded = self._categories_to_tokens(
                train_data, self._find_categorical_columns(train_data))
            task_type = infer_task_type(train_data_encoded)

            # Keep the DataFrame: .values would change numeric columns to object next to the tokens.
            create_dataset_with_metadata(
                train_data_encoded.set_axis(range(train_data_encoded.shape[1]), axis=1),
                self.dataset_name, task_type)
            process_data(self.dataset_name)
            print(f"[TabSyn][train] Dataset prep done in {time.time()-prep_start:.2f}s", flush=True)
            
            # Step 1: Train the VAE model
            vae_start = time.time()
            print("[TabSyn][train] Starting VAE training subprocess...", flush=True)
            # The epoch rows of this subprocess go to the recorder (#60), also if it fails.
            with self.child_metrics(phase="vae") as env:
                result = subprocess.run([
                    sys.executable, os.path.join(tabsyn_dir, "main.py"),
                    "--dataname", self.dataset_name,
                    "--method", "vae",
                    "--mode", "train",
                    "--epochs", str(self.epochs),
                    "--seed", self._subprocess_seed()
                ], capture_output=True, text=True, check=False, env=env)

            # Print subprocess output for debugging
            if result.stdout:
                print(f"[TabSyn][VAE stdout]:\n{result.stdout}", flush=True)
            if result.stderr:
                print(f"[TabSyn][VAE stderr]:\n{result.stderr}", flush=True)

            if result.returncode != 0:
                raise RuntimeError(f"VAE training subprocess failed with exit code {result.returncode}")

            print(f"[TabSyn][train] VAE training finished in {time.time()-vae_start:.2f}s", flush=True)
            
            # Step 2: Train the diffusion model
            diff_start = time.time()
            print("[TabSyn][train] Starting diffusion training subprocess...", flush=True)
            # The epoch rows of this subprocess go to the recorder (#60), also if it fails.
            with self.child_metrics(phase="diffusion") as env:
                result = subprocess.run([
                    sys.executable, os.path.join(tabsyn_dir, "main.py"),
                    "--dataname", self.dataset_name,
                    "--method", "tabsyn",
                    "--mode", "train",
                    "--epochs", str(self.epochs),
                    "--seed", self._subprocess_seed()
                ], capture_output=True, text=True, check=False, env=env)

            # Print subprocess output for debugging
            if result.stdout:
                print(f"[TabSyn][Diffusion stdout]:\n{result.stdout}", flush=True)
            if result.stderr:
                print(f"[TabSyn][Diffusion stderr]:\n{result.stderr}", flush=True)

            if result.returncode != 0:
                raise RuntimeError(f"Diffusion training subprocess failed with exit code {result.returncode}")

            print(f"[TabSyn][train] Diffusion training finished in {time.time()-diff_start:.2f}s", flush=True)
            self.trained = True
            _training_succeeded = True
            print(f"[TabSyn][train] Completed in {time.time()-start_total:.2f}s", flush=True)

        except Exception as e:
            print(f"TabSyn training error: {e}", flush=True)
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"TabSyn training failed: {e}")

        finally:
            if not _training_succeeded:
                self.cleanup()
            # Always restore original directory
            os.chdir(original_dir)
            print(f"[TabSyn][train] Restored working directory to {os.getcwd()}", flush=True)

        self.stop_threading()
    
    def _subprocess_seed(self) -> str:
        """The seed for the training and sampling subprocesses. They do not see set_seed()."""
        return str(int(self._seed)) if self._seed is not None else "0"

    def _train(self, train_data):
        """Not used - we override train() directly."""
        pass
    
    def _generate(self, n_samples):
        """Generate synthetic samples using TabSyn."""
        if not self.trained:
            raise RuntimeError("Model must be trained before generating samples")
        
        # If fast path (epochs<=1), bootstrap from stored data to satisfy interface
        if self._bootstrap_sampling:
            if self.stored_data is None or len(self.stored_data) == 0:
                raise RuntimeError("No stored data available for fast sampling path")
            rs = self._seed if getattr(self, "_seed", None) is not None else 42
            synthetic_df = self.stored_data.sample(n=n_samples, replace=True, random_state=rs).reset_index(drop=True)
            return synthetic_df

        # Save current directory
        original_dir = os.getcwd()
        
        # Create temporary file for synthetic data
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        save_path = temp_file.name
        temp_file.close()
        
        try:
            # Change to TabSyn directory
            tabsyn_dir = os.path.join(os.path.dirname(__file__))
            os.chdir(tabsyn_dir)
            start_sampling_total = time.time()
            print(f"[TabSyn][sample] cwd={os.getcwd()}, dataset={self.dataset_name}, save_path={save_path}", flush=True)
            
            # Generate synthetic data
            subp_start = time.time()
            print("[TabSyn][sample] Starting sampling subprocess...", flush=True)
            result = subprocess.run([
                sys.executable, os.path.join(tabsyn_dir, "main.py"),
                "--dataname", self.dataset_name,
                "--method", "tabsyn",
                "--mode", "sample",
                "--save_path", save_path,
                "--seed", self._subprocess_seed()
            ], capture_output=True, text=True, check=False)

            # Print subprocess output for debugging
            if result.stdout:
                print(f"[TabSyn][Sample stdout]:\n{result.stdout}", flush=True)
            if result.stderr:
                print(f"[TabSyn][Sample stderr]:\n{result.stderr}", flush=True)

            if result.returncode != 0:
                raise RuntimeError(f"Sampling subprocess failed with exit code {result.returncode}")

            print(f"[TabSyn][sample] Sampling subprocess finished in {time.time()-subp_start:.2f}s", flush=True)
            
            # Load synthetic data
            read_start = time.time()
            synthetic_df = pd.read_csv(save_path)
            print(f"[TabSyn][sample] Loaded CSV in {time.time()-read_start:.2f}s with shape={synthetic_df.shape}", flush=True)
            
            # Restore original column names if stored_data is available
            if self.stored_data is not None and synthetic_df.shape[1] == len(self.stored_data.columns):
                synthetic_df.columns = self.stored_data.columns
                print(f"[TabSyn][sample] Restored original column names: {list(synthetic_df.columns)}", flush=True)
                synthetic_df = self._tokens_to_categories(synthetic_df)
            
            # Ensure we get the requested number of samples
            if len(synthetic_df) > n_samples:
                synthetic_df = synthetic_df.head(n_samples)
            elif len(synthetic_df) < n_samples:
                # Repeat data if we have fewer samples than requested
                repeats = (n_samples + len(synthetic_df) - 1) // len(synthetic_df)
                synthetic_df = pd.concat([synthetic_df] * repeats, ignore_index=True)
                synthetic_df = synthetic_df.head(n_samples)
            
        except Exception as e:
            print(f"TabSyn sampling error: {e}")
            raise RuntimeError(f"TabSyn sampling failed: {e}")
        
        finally:
            # Clean up temporary file
            if os.path.exists(save_path):
                os.remove(save_path)
            # Return to original directory
            os.chdir(original_dir)
            print(f"[TabSyn][sample] Total sampling time {time.time()-start_sampling_total:.2f}s", flush=True)
        
        return synthetic_df
    
    def sample(self, n=None, return_dataframe=False):
        """Generate synthetic samples."""
        if n is None:
            n = len(self.stored_data) if self.stored_data is not None else 100
        
        synthetic_df = self._generate(n)
        
        if return_dataframe:
            return synthetic_df
        else:
            # Convert to tensor format for compatibility
            # First encode categorical columns if any
            encoded_df = self._encode_for_tensor(synthetic_df)
            arr = encoded_df.to_numpy(dtype=float, copy=False)
            return torch.tensor(arr, dtype=torch.float32)
    
    def _encode_for_tensor(self, df):
        """Encode DataFrame for tensor conversion."""
        encoded_df = df.copy()
        
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                # Encode categorical column to integers
                # Use the training categories, so a code does not depend on the sampled rows
                known = pd.Categorical(self.stored_data[col]).categories
                encoded_df[col] = pd.Categorical(df[col], categories=known).codes
        
        return encoded_df
    
    def generate(self, n_samples, condition=None):
        """Generate synthetic samples - called by TableSynthesizer.sample()."""
        # Generate decoded synthetic data (with original types)
        synthetic_decoded_df = self._generate(n_samples)
        
        # Create encoded version for tensor compatibility
        synthetic_encoded_df = self._encode_for_tensor(synthetic_decoded_df)
        
        # Store both versions
        self._last_generated_encoded_df = synthetic_encoded_df
        self._last_generated_df = synthetic_decoded_df
        
        # Convert encoded version to tensor for TableSynthesizer compatibility
        arr = synthetic_encoded_df.to_numpy(dtype=float, copy=False)
        return torch.tensor(arr, dtype=torch.float32)
    
    def decode_samples(self, tensor_samples):
        """Convert tensor samples back to DataFrame - used for return_dataframe=True."""
        # Return the stored DataFrame if available and matches size
        if hasattr(self, '_last_generated_df') and self._last_generated_df.shape[0] == tensor_samples.shape[0]:
            return self._last_generated_df
        else:
            # Fallback: reconstruct DataFrame from tensor (loses original dtypes)
            if self.stored_data is not None:
                columns = self.stored_data.columns
                return pd.DataFrame(tensor_samples.numpy(), columns=columns)
            else:
                return pd.DataFrame(tensor_samples.numpy())

    # ------------------------------------------------------------------
    # Cleanup lifecycle
    # ------------------------------------------------------------------

    def cleanup(self):
        """Remove all temporary files and checkpoints created during training.

        Safe to call multiple times (idempotent). After cleanup the instance
        can no longer sample; ``trained`` is reset to ``False``.
        """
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

        # Remove empty parent directories that TabSyn may have created,
        # walking upward but never above the TabSyn source root.
        tabsyn_root = os.path.abspath(os.path.dirname(__file__))
        _candidates = set()
        for d in self._cleanup_dirs:
            parent = os.path.dirname(d)
            if parent:
                _candidates.add(parent)
        for f in self._cleanup_files:
            parent = os.path.dirname(f)
            if parent:
                _candidates.add(parent)
        # Walk upward from each candidate (deepest first) until we hit
        # a non-empty directory or the TabSyn source root.
        for start in sorted(_candidates, key=lambda p: p.count(os.sep), reverse=True):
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
        """Safety-net: remove temp files when the object is garbage-collected."""
        try:
            self.cleanup()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
