import contextlib
import functools
import tempfile
import torch
import threading
import pandas as pd
import numpy as np
import logging
import random
import os
from pathlib import Path
from typing import Optional, Dict, Any
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder

# Import managers as strict dependencies
from . import model_file
from .data_manager import DataManager
from .config_manager import ConfigManager
from .training import TrainingSettings, setting_alias

from .data_loader import DataLoader as FileDataLoader

logger = logging.getLogger(__name__)


class SimpleTensorDataset(torch.utils.data.Dataset):
  """Pickle-safe dataset wrapper that returns tensor rows directly."""

  def __init__(self, tensor):
    self.tensor = tensor

  def __len__(self):
    return self.tensor.size(0)

  def __getitem__(self, idx):
    return self.tensor[idx]


class BaseSynthesizer:

  """
    The parent class for all synthetic models. This class provides a template for defining custom synthesizers. 
    Subclasses should override the following methods as needed: __init__(), train(), generate(), get_state(), 
    load_state(), and optionally init_model().

    Attributes
    ----------
    model_loaded : bool
        Indicates whether the model is loaded.
    checkpoint_interval_seconds : int or None
        Interval in seconds to checkpoint during training.
    current_training_loss : float or None
        Current loss during training.
    current_epoch : int
        Current epoch in the training process.
    _epochs : int or None
        Total number of epochs for training.
    passed_training_time : float
        Total time passed in training.
    timer : threading.Timer or None
        Timer for periodic updates during training.
    messageSender : MessageSender or None
        Instance of MessageSender for reporting training progress.

    Methods
    -------
    __init__(checkpoint_interval_seconds=None, epochs=None, messageSender=None, **args, **kwargs)
        Initializes important parameters for the model with the option to use default values for unspecified parameters.

    train(train_data)
        Trains the synthesizer model.

    generate(n)
        Generates synthetic data samples.

    set_device(device=None)
        Sets the computation device for the model.

    init_model(train_data)
        Initializes attributes of the synthesizer.

    get_state()
        Retrieves necessary model states and parameters into a dictionary.

    load_state(checkpoint)
        Loads the model state from a checkpoint dictionary.

    start_threading()
        Initiates a timer for sending information to a client at regular intervals.

    stop_threading()
        Ends threading by cancelling the timer.

    update_frontend()
        Calculates and sends important training progress information to the client.
  """

  # The number of epochs lives in self.train_settings. _epochs is the old name.
  _epochs = setting_alias("epochs")

  _timer_active = False
  timer = None

  def __init_subclass__(cls, **kwargs):
    """Stop the progress timer when the train() of a subclass ends, also when it fails (#49).

    Many subclasses replace train() and call stop_threading() only at its end.
    """
    super().__init_subclass__(**kwargs)
    train = cls.__dict__.get("train")
    if train is None:
      return

    @functools.wraps(train)
    def train_and_stop_timer(self, *args, **kwargs):
      try:
        return train(self, *args, **kwargs)
      finally:
        self._cancel_timer()

    cls.train = train_and_stop_timer

  def __init__(self, data_info=None, checkpoint_interval_seconds=None, epochs=None, messageSender=None, seed: int = None,
               enable_data_manager: bool = True, enable_config_manager: bool = True,
               data_dir: Optional[str] = None, config_dir: Optional[str] = None, **kwargs):
    """
      Init important parameters for the model. You can enter parameters from the configuration json file. Parameters with no specification provided will use default values.

      Args:
          data_info: Information about data transformation
          checkpoint_interval_seconds: Interval for checkpointing during training
          epochs: Number of training epochs
          messageSender: Message sender for reporting progress
          seed: Random seed for reproducibility
          enable_data_manager: Enable DataManager for unified storage (default: True)
          enable_config_manager: Enable ConfigManager for configuration (default: True)
          data_dir: Base directory for data storage (default: 'data')
          config_dir: Directory for configuration files (default: 'config')
          **kwargs: Additional arguments
    """
    self.model_loaded = False
    self.checkpoint_interval_seconds = checkpoint_interval_seconds
    self.current_training_loss = None
    self.current_epoch = 0
    self.train_settings = self.__dict__.get("train_settings") or TrainingSettings()
    self._epochs = epochs
    self.passed_training_time = 0
    self.timer =None
    self.messageSender = messageSender
    self.data_info = data_info
    # Reproducibility
    self._seed = seed

    # Encoding components
    self.encoders = {}
    self.column_info = {}
    self.encoded_data = None
    self.feature_names = []
    # Logger
    self._logger = logging.getLogger(__name__)

    # Initialize managers
    self.data_manager = None
    self.config_manager = None

    if enable_data_manager:
        model_name = self.__class__.__name__
        self.data_manager = DataManager(model_name, base_data_dir=data_dir)
        self._logger.info(f"DataManager initialized for {model_name}")

    if enable_config_manager:
        self.config_manager = ConfigManager(config_dir=config_dir)
        self._logger.info("ConfigManager initialized")
  
  def train(
        self,
        train_data,
        batch_size=32
    ):
    """Train a synthesizer:
        Args:
            train_data:
                Either a pandas DataFrame (will be encoded automatically) or 
                a tensor dataloader object containing preprocessed training data.
            batch_size (int): Batch size for DataLoader creation when input is DataFrame.
        Returns:
            No return value.
    """
    self.start_threading()
    try:
        # Set seed deterministically if provided
        self.set_seed(self._seed)
        # Keep a device that the model set in __init__ (for example cuda=False).
        # Auto-detect only when no device is set (#102).
        self.set_device(getattr(self, 'device', None))

        # Handle different input types
        if isinstance(train_data, pd.DataFrame):
            train_data = self._prepare_dataloader_from_dataframe(train_data, batch_size)
        elif not hasattr(train_data, '__iter__') or not hasattr(train_data, 'dataset'):
            raise ValueError("train_data must be either a pandas DataFrame or a torch DataLoader")

        self._train(train_data)
        self.stop_threading()  # reports "Training completed!", so not after a failure
    finally:
        self._cancel_timer()   # after a failure, the timer must not start itself again (#49)

  def train_from_csv(self, file_path: str, optimize_memory: bool = False, batch_size: int = 32):
    """
    Train synthesizer directly from a CSV file.
    
    Args:
        file_path: Path to the CSV file
        optimize_memory: If True, apply memory optimization (downcasting, categorical conversion)
        batch_size: Batch size for DataLoader creation
    
    Raises:
        ImportError: If DataLoader is not available
        FileNotFoundError: If the file does not exist
    """
    if FileDataLoader is None:
        raise ImportError("DataLoader not available. Please ensure data_loader package is installed.")
    
    loader = FileDataLoader()
    df = loader.load(file_path, optimize_memory=optimize_memory)
    self.train(df, batch_size=batch_size)

  def train_from_parquet(self, file_path: str, optimize_memory: bool = False, batch_size: int = 32):
    """
    Train synthesizer directly from a Parquet file.
    
    Args:
        file_path: Path to the Parquet file
        optimize_memory: If True, apply memory optimization (downcasting, categorical conversion)
        batch_size: Batch size for DataLoader creation
    
    Raises:
        ImportError: If DataLoader is not available
        FileNotFoundError: If the file does not exist
    """
    if FileDataLoader is None:
        raise ImportError("DataLoader not available. Please ensure data_loader package is installed.")
    
    loader = FileDataLoader()
    df = loader.load(file_path, optimize_memory=optimize_memory)
    self.train(df, batch_size=batch_size)

  def set_recorder(self, recorder):
    """Attach a stg.run_metrics.Recorder. Then report() sends the training metrics to it."""
    self._recorder = recorder

  @property
  def recording(self):
    """True if a recorder is attached. Use it to skip the cost of a metric that nobody records."""
    return getattr(self, "_recorder", None) is not None

  def report(self, **values):
    """Report training metrics (step=, epoch=, samples=, loss=, ...). No recorder: no effect."""
    recorder = getattr(self, "_recorder", None)
    if recorder is not None:
        recorder.report(**values)

  @contextlib.contextmanager
  def child_metrics(self, **tags):
    """Give the environment for a training subprocess, and keep the rows that it writes.

    Use the value as ``env=`` of the subprocess. If a recorder is attached, the
    environment names a new local file in ``run_metrics.CHILD_METRICS_ENV``. The
    subprocess appends one JSON row for each epoch to it, with ``time`` as
    ``time.time()``. When the block ends, also with an error, each row goes to
    ``report()`` with ``tags`` added, and the file is deleted.
    """
    from .run_metrics import CHILD_METRICS_ENV, read_child_metrics
    env = {k: v for k, v in os.environ.items() if k != CHILD_METRICS_ENV}
    if not self.recording:
      yield env
      return
    fd, path = tempfile.mkstemp(prefix="stg-child-metrics-", suffix=".jsonl")
    os.close(fd)
    env[CHILD_METRICS_ENV] = path
    try:
      yield env
    finally:
      try:
        for row in read_child_metrics(path):
          at = row.pop("time", None)
          self.report(**{**row, **tags}, at=at if isinstance(at, (int, float)) else None)
      finally:
        os.unlink(path)

  def _train(self, train_data):
    raise NotImplementedError("Training method need to be implemented by child synthesizers!")
    
  def generate(self, n, condition=None):
    """Sample data similar to the training data.
    Args:
        n (int):
            Number of samples to generate.
        condition (torch.dataloader): 
            A dataloader contains instance level condition to be generated based on.
    Returns:
        torch.tensor()
    """
        
    return self._generate(n, condition)

  def fit(self, data, batch_size=32):
    """sklearn-style interface for training.
    
    This is a convenience method that delegates to train().
    Provided for sklearn compatibility.
    
    Args:
        data: Either a pandas DataFrame or a torch DataLoader
        batch_size: Batch size for DataLoader creation when input is DataFrame
    """
    self.train(data, batch_size=batch_size)

  def sample(self, n_samples, return_dataframe=False):
    """sklearn-style interface for generation.
    
    This is a convenience method that delegates to generate() and optionally
    decodes the output to a DataFrame.
    
    Args:
        n_samples: Number of samples to generate
        return_dataframe: If True, decode samples to DataFrame format
    
    Returns:
        torch.Tensor or pd.DataFrame: Generated samples
    """
    synth_data = self.generate(n_samples)
    if return_dataframe and hasattr(self, 'decode_samples'):
        return self.decode_samples(synth_data)
    return synth_data

  def _generate(self, n, condition=None):
    raise NotImplementedError("Generating method need to be implemented by child synthesizers!")

  def set_device(self, device=None):
        """
        Set the device to be used for training ('cuda', 'mps', 'cpu', or 'auto').

        Args:
            device (str or torch.device): Device to use. Options:
                - 'cuda': Use NVIDIA GPU (requires CUDA)
                - 'mps': Use Apple Silicon GPU (requires macOS with M1/M2/M3)
                - 'cpu': Use CPU
                - 'auto': Automatically detect best available device
                - None: Same as 'auto'
                - torch.device: Directly provide torch device object

        Note:
            For GPU training, ensure PyTorch is installed with CUDA support:
            - CUDA 13.0+ for Blackwell (SM 12.1+): pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu130
            - CUDA 12.4 for most GPUs: pip install torch --index-url https://download.pytorch.org/whl/cu124
        """
        if device is None or device == 'auto':
            # Auto-detect best device
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logger.info(f"Using CUDA GPU: {gpu_name} ({gpu_memory:.1f} GB)")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
                logger.info("Using Apple Silicon GPU (MPS)")
            else:
                self.device = torch.device("cpu")
                logger.info("Using CPU (GPU not available)")
        elif isinstance(device, str):
            if device == 'cuda':
                if not torch.cuda.is_available():
                    logger.warning("CUDA requested but not available. Falling back to CPU.")
                    self.device = torch.device("cpu")
                else:
                    self.device = torch.device("cuda")
                    gpu_name = torch.cuda.get_device_name(0)
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    logger.info(f"Using CUDA GPU: {gpu_name} ({gpu_memory:.1f} GB)")
            elif device == 'mps':
                if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                    logger.warning("MPS requested but not available. Falling back to CPU.")
                    self.device = torch.device("cpu")
                else:
                    self.device = torch.device("mps")
                    logger.info("Using Apple Silicon GPU (MPS)")
            elif device == 'cpu':
                self.device = torch.device("cpu")
                logger.info("Using CPU")
            else:
                logger.warning(f"Unknown device '{device}'. Using auto-detection.")
                self.set_device('auto')
                return
        else:
            # torch.device object provided
            self.device = device
            logger.info(f"Using device: {device}")

        # Set _device for backward compatibility
        self._device = self.device

  def get_optimal_batch_size(self, dataset_size, default_batch_size=128):
        """
        Calculate optimal batch size based on GPU memory and dataset size.

        Args:
            dataset_size (int): Number of samples in the dataset
            default_batch_size (int): Default batch size if GPU not available

        Returns:
            int: Recommended batch size

        Note:
            This is a heuristic. Actual optimal batch size depends on model architecture.
        """
        if not hasattr(self, 'device'):
            self.set_device('auto')

        if self.device.type == 'cuda':
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

            # Heuristic: adjust batch size based on GPU memory
            if gpu_memory_gb >= 80:  # High-end GPUs (A100, H100, GB10, etc.)
                batch_size = min(512, dataset_size // 2)
            elif gpu_memory_gb >= 40:  # Mid-high GPUs (A6000, RTX 6000, etc.)
                batch_size = min(256, dataset_size // 4)
            elif gpu_memory_gb >= 16:  # Consumer high-end (RTX 4090, RTX 3090, etc.)
                batch_size = min(128, dataset_size // 8)
            elif gpu_memory_gb >= 8:   # Consumer mid-range (RTX 4070, RTX 3070, etc.)
                batch_size = min(64, dataset_size // 10)
            else:                       # Entry-level GPUs
                batch_size = min(32, dataset_size // 10)

            logger.info(f"Recommended batch size for {gpu_memory_gb:.1f}GB GPU: {batch_size}")
            return batch_size
        else:
            # CPU or MPS - use conservative batch size
            return min(default_batch_size, dataset_size // 10)
  
  def set_seed(self, seed: int = None):
    """Set random seeds for reproducibility across torch, numpy, and python's random."""
    if seed is None:
        return
    try:
        random.seed(seed)
    except Exception:
        pass
    try:
        np.random.seed(seed)
    except Exception:
        pass
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

  
  def init_model(self, train_data):
    """Initialize attributes of the synthesizer"""
    pass
  
  def _prepare_dataloader_from_dataframe(self, df, batch_size=32):
    """Convert pandas DataFrame to encoded tensor DataLoader"""
    # Encode the DataFrame
    encoded_df, data_info = self._encode_dataframe(df)
    
    # Derive data_info from the data unless the caller supplied it; a derived
    # data_info is replaced on refit so it always matches the current schema.
    if self.data_info is None or getattr(self, '_data_info_is_derived', False):
        self.data_info = data_info
        self._data_info_is_derived = True
    
    # Convert to tensor
    tensor_data = torch.tensor(encoded_df.values, dtype=torch.float32)
    
    # Create dataset and dataloader
    # Note: dataset class is module-level to keep checkpoints pickle-safe.
    dataset = SimpleTensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader
  
  def _encode_dataframe(self, df):
    """Encode DataFrame using default or custom encoding methods"""
    # Every fit starts clean: no encoder from an earlier schema may survive.
    self.encoders = {}
    if hasattr(self, '_custom_encode_dataframe'):
        return self._custom_encode_dataframe(df)
    else:
        return self._default_encode_dataframe(df)
  
  def _find_categorical_columns(self, df):
    """Columns to model as categories: not numeric, or categorical in data_info.

    main.py gives class labels as whole numbers, so the dtype alone is not enough (#87).
    """
    transform_info = (self.data_info or {}).get('transform_info', {})
    declared = {name for info in transform_info.values()
                for name, kind in info.get('transformed_dtypes', {}).items()
                if kind in ('categorical', 'binary')}
    return [col for col in df.columns
            if col in declared or not pd.api.types.is_numeric_dtype(df[col])]

  def _categories_to_tokens(self, df, columns):
    """Replace each category with a text token ("c0", "c1", ...) and remember the categories.

    A token stays text in a CSV file. A label such as 1 or "01" becomes a number.
    """
    df = df.copy()
    self._token_columns = {}
    for col in columns:
        categorical = pd.Categorical(df[col])
        self._token_columns[col] = (categorical.categories, df[col].dtype)
        df[col] = pd.Series([f'c{code}' for code in categorical.codes], index=df.index, dtype=object)
    return df

  def _tokens_to_categories(self, df):
    """Undo _categories_to_tokens. The token "c-1" is a missing value."""
    df = df.copy()
    for col, (categories, dtype) in self._token_columns.items():
        codes = df[col].str[1:].astype(int)
        df[col] = pd.Series(pd.Categorical.from_codes(codes, categories), index=df.index).astype(dtype)
    return df

  def _default_encode_dataframe(self, df):
    """Default encoding: MinMax for numerical, OneHot for categorical"""
    df = df.copy()
    encoded_df = pd.DataFrame()
    data_info = {'transform_info': {}, 'encoded_width': 0, 'original_size': len(df)}
    
    # Identify column types
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    start_idx = 0
    
    # Process numerical columns
    for col in numerical_cols:
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df[[col]])
        encoded_df[f'{col}_scaled'] = scaled_data.flatten()
        
        self.encoders[col] = {'type': 'minmax', 'encoder': scaler}
        
        data_info['transform_info'][col] = {
            'original_dtype': 'continuous',
            'start_idx': start_idx,
            'end_idx': start_idx + 1,
            'transformed_dtypes': {f'{col}_scaled': 'continuous'},
            'empirical_dist': []
        }
        start_idx += 1
    
    # Process categorical columns  
    for col in categorical_cols:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded_data = encoder.fit_transform(df[[col]])
        
        # Get feature names
        feature_names = encoder.get_feature_names_out([col])
        for i, feature_name in enumerate(feature_names):
            encoded_df[feature_name] = encoded_data[:, i]
        
        # Training frequency per category (encoder order) breaks ties on decode.
        self.encoders[col] = {'type': 'onehot', 'encoder': encoder,
                              'frequencies': encoded_data.mean(axis=0)}
        
        # Calculate empirical distribution
        empirical_dist = df[col].value_counts(normalize=True).values.tolist()
        
        data_info['transform_info'][col] = {
            'original_dtype': 'categorical',
            'start_idx': start_idx,
            'end_idx': start_idx + len(feature_names),
            'transformed_dtypes': {fn: 'binary' for fn in feature_names},
            'empirical_dist': empirical_dist
        }
        start_idx += len(feature_names)
    
    data_info['encoded_width'] = encoded_df.shape[1]
    # Remembered so decode_samples can restore the input's schema.
    self._column_order = df.columns.tolist()
    self._column_dtypes = df.dtypes.to_dict()
    self.encoded_data = encoded_df
    self.feature_names = encoded_df.columns.tolist()
    
    return encoded_df, data_info
  
  def decode_samples(self, samples):
    """Decode generated samples back to original DataFrame format"""
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    
    # Convert to DataFrame with encoded feature names
    encoded_df = pd.DataFrame(samples, columns=self.feature_names)
    decoded_df = pd.DataFrame()
    
    # Reverse the encoding process
    for original_col, encoder_info in self.encoders.items():
        if encoder_info['type'] == 'minmax':
            # Find the scaled column
            scaled_col = f'{original_col}_scaled'
            if scaled_col in encoded_df.columns:
                decoded_values = encoder_info['encoder'].inverse_transform(
                    encoded_df[[scaled_col]]
                ).flatten()
                decoded_df[original_col] = decoded_values
        
        elif encoder_info['type'] == 'onehot':
            # Find all encoded columns for this original column
            encoder = encoder_info['encoder']
            feature_names = encoder.get_feature_names_out([original_col])
            
            if all(fn in encoded_df.columns for fn in feature_names):
                # Nearest category = largest value. Ties (including all-zero
                # rows, which sklearn decodes to None) go to the category that
                # was most frequent in training.
                block = encoded_df[feature_names].to_numpy(dtype=float)
                freq = encoder_info.get('frequencies', np.zeros(block.shape[1]))
                is_best = block >= block.max(axis=1, keepdims=True)
                idx = np.where(is_best, freq, -np.inf).argmax(axis=1)
                decoded_df[original_col] = encoder.categories_[0][idx]

    # Restore integer dtypes: generators emit continuous values, so round first.
    for col, dtype in getattr(self, '_column_dtypes', {}).items():
        if col in decoded_df.columns and pd.api.types.is_integer_dtype(dtype):
            decoded_df[col] = decoded_df[col].astype(float).round().astype(dtype)

    # Restore the input's column order.
    column_order = getattr(self, '_column_order', None)
    if column_order:
        decoded_df = decoded_df[[c for c in column_order if c in decoded_df.columns]]

    return decoded_df
        
  # Not in a saved model: these are the encoded training table, and samples that can be copies of rows.
  _NOT_SAVED = ("encoded_data", "_last_generated_df", "_last_generated_encoded_df")

  def _rows_in_saved_model(self):
    """What a saved model contains of the training rows, as text for a warning. None: no rows."""
    return None

  def _warn_saved_rows(self):
    rows = self._rows_in_saved_model()
    if rows:
        logger.warning("The saved %s model contains %s. Do not share the file.",
                       type(self).__name__.removesuffix("Synthesizer"), rows)

  # A model that can sample without the rows has _forget_table(table). It keeps what sampling
  # needs, and removes the rows. train() calls it, and also the load of an old file.

  def __getstate__(self):
    self._warn_saved_rows()
    return {name: value for name, value in self.__dict__.items() if name not in self._NOT_SAVED}

  def __setstate__(self, state):
    self.__dict__.update({name: value for name, value in state.items() if name not in self._NOT_SAVED})
    self.encoded_data = None
    table = self.__dict__.get("stored_data")
    old_table = table is not None and "_table" not in state and hasattr(self, "_forget_table")
    if old_table or state.get("encoded_data") is not None:
        self._warn_old_file()
    if old_table:
        del self.stored_data
        self._forget_table(table)

  def _warn_old_file(self):
    logger.warning("This %s file is from an earlier version, and it contains the full training table. Do not share "
                   "the file. Save the model again, and delete the old file.",
                   type(self).__name__.removesuffix("Synthesizer"))

  def get_state(self):
    """Write necessary model states and parameters into one dictionary. """
    pass


  def load_state(self, checkpoint):
    """Load state from a checkpoint dictionary"""
    pass

  # ============================================================================
  # DataManager Integration Methods
  # ============================================================================

  def save_checkpoint_to_manager(self, checkpoint_name: str = None, metadata: Optional[Dict] = None):
    """
    Save model checkpoint using DataManager.

    Args:
        checkpoint_name: Name for the checkpoint (default: 'epoch_{current_epoch}')
        metadata: Optional metadata to save with checkpoint

    Returns:
        Path to saved checkpoint or None if DataManager not enabled
    """
    if self.data_manager is None:
        self._logger.warning("DataManager not enabled, checkpoint not saved")
        return None

    # Get model state
    checkpoint_data = self.get_state()

    # Auto-generate checkpoint name if not provided
    if checkpoint_name is None:
        checkpoint_name = f"epoch_{self.current_epoch}"

    # Add automatic metadata
    auto_metadata = {
        'epoch': self.current_epoch,
        'model_type': self.__class__.__name__,
        'seed': self._seed
    }
    if self.current_training_loss is not None:
        auto_metadata['loss'] = float(self.current_training_loss)

    # Merge with user-provided metadata
    if metadata:
        auto_metadata.update(metadata)

    # Save checkpoint
    checkpoint_path = self.data_manager.save_checkpoint(
        checkpoint_data,
        checkpoint_name,
        metadata=auto_metadata
    )

    self._logger.info(f"Checkpoint saved: {checkpoint_path}")
    return checkpoint_path

  def load_checkpoint_from_manager(self, checkpoint_name: str = 'final_model'):
    """
    Load model checkpoint using DataManager.

    Args:
        checkpoint_name: Name of the checkpoint to load

    Returns:
        True if loaded successfully, False otherwise
    """
    if self.data_manager is None:
        self._logger.warning("DataManager not enabled, cannot load checkpoint")
        return False

    # Get the file path to the checkpoint
    checkpoint_path = self.data_manager.checkpoints_dir / f'{checkpoint_name}.pt'

    if not checkpoint_path.exists():
        self._logger.warning(f"Checkpoint '{checkpoint_name}' not found at {checkpoint_path}")
        return False

    # Load the checkpoint file
    checkpoint_data = model_file.load(checkpoint_path, getattr(self, "file_classes", None))

    # Pass the checkpoint data directly to load_state
    # The checkpoint dict contains both the model state and metadata
    if 'checkpoint' in checkpoint_data:
        # New format: wrapped with metadata
        self.load_state(checkpoint_data['checkpoint'])
        metadata = checkpoint_data.get('metadata', {})
    else:
        # Old format: direct state dict
        self.load_state(checkpoint_data)
        metadata = {}

    # Restore epoch and metadata if available
    if 'epoch' in metadata:
        self.current_epoch = metadata['epoch']

    self._logger.info(f"Checkpoint loaded: {checkpoint_name}, metadata: {metadata}")
    return True

  def save_samples_to_manager(self, samples, sample_name: str = None,
                               format: str = 'csv', metadata: Optional[Dict] = None):
    """
    Save generated samples using DataManager.

    Args:
        samples: Generated samples (DataFrame, tensor, or array)
        sample_name: Name for the samples (default: 'samples_epoch_{current_epoch}')
        format: Output format ('csv', 'pickle', 'parquet')
        metadata: Optional metadata

    Returns:
        Path to saved samples or None if DataManager not enabled
    """
    if self.data_manager is None:
        self._logger.warning("DataManager not enabled, samples not saved")
        return None

    # Auto-generate sample name if not provided
    if sample_name is None:
        sample_name = f"samples_epoch_{self.current_epoch}"

    # Add automatic metadata
    auto_metadata = {
        'epoch': self.current_epoch,
        'model_type': self.__class__.__name__,
        'seed': self._seed
    }
    if metadata:
        auto_metadata.update(metadata)

    # Save samples
    samples_path = self.data_manager.save_samples(
        samples,
        sample_name,
        format=format,
        metadata=auto_metadata
    )

    self._logger.info(f"Samples saved: {samples_path}")
    return samples_path

  def save_preprocessed_data_to_manager(self, data_dict: Dict, dataset_name: str,
                                        metadata: Optional[Dict] = None):
    """
    Save preprocessed data using DataManager.

    Args:
        data_dict: Dictionary containing preprocessed data
        dataset_name: Name for the dataset
        metadata: Optional metadata

    Returns:
        Path to saved data or None if DataManager not enabled
    """
    if self.data_manager is None:
        self._logger.warning("DataManager not enabled, data not saved")
        return None

    data_path = self.data_manager.save_preprocessed_data(
        data_dict,
        dataset_name,
        metadata=metadata
    )

    self._logger.info(f"Preprocessed data saved: {data_path}")
    return data_path

  # ============================================================================
  # ConfigManager Integration Methods
  # ============================================================================

  def load_config_from_manager(self, profile: str = 'default'):
    """
    Load configuration for this model using ConfigManager.

    Args:
        profile: Configuration profile to load

    Returns:
        Configuration dictionary or None if ConfigManager not enabled
    """
    if self.config_manager is None:
        self._logger.warning("ConfigManager not enabled, cannot load config")
        return None

    model_name = self.__class__.__name__
    config = self.config_manager.load_config(model_name, profile=profile)

    self._logger.info(f"Config loaded for {model_name}, profile: {profile}")
    return config

  def apply_config(self, config: Dict):
    """
    Apply configuration to model parameters.

    Args:
        config: Configuration dictionary to apply

    Note:
        Subclasses should override this method to apply model-specific configs
    """
    # Apply training configuration
    if 'training' in config:
        if 'epochs' in config['training']:
            self._epochs = config['training']['epochs']
        # Subclasses can override to apply more parameters

    self._logger.info(f"Configuration applied: {config.keys()}")
    
  def start_threading(self):
    """
    It initiates a timer which sends info to a client every interval. 
    Interval length is defined by checkpoint_interval_seconds. 
    """
    
    if self.checkpoint_interval_seconds is not None:
      self._logger.debug("Progress thread started")
      self._timer_active = True
      self._start_timer()

  def _start_timer(self):
    self.timer = threading.Timer(self.checkpoint_interval_seconds, self.update_frontend)
    self.timer.daemon = True  # an active timer must not keep the process alive (#49)
    self.timer.start()

  def _cancel_timer(self):
    """Stop the timer, also if update_frontend() runs at this moment. It sends no message."""
    self._timer_active = False
    if self.timer is not None:
      self.timer.cancel()

  def stop_threading(self):
    """
    This function ends threading by cancelling the timer and set the current_epoch to exceed the _epochs. 
    """
    # No need to do anything if checkpoint_interval_seconds is None.
    if self.checkpoint_interval_seconds is None:
       return
    self.current_epoch = (self._epochs or 0) + 1  # some models have no epochs
    # Let front end know that the training is finished
    self.update_frontend()
    self._cancel_timer()

  def update_frontend(self):
      """
      This function calculates important training progresses and send to client: 
      Things to be passed:
      1, current_loss
      2, remaining_epochs
      3, estimated_remaining_time
      4, message
      And start a new timer if the training has not finished. 
      """
      epochs = self._epochs or 0  # some models have no epochs
      # If training has not started, return a message saying the transformation is ongoing. 
      # Currently we have no mean of tracking transformation progress.
      if self.current_epoch == 0:
          current_loss = estimated_remaining_time = remaining_epochs = float('inf')
          message = "Transforming real dataset.."
      elif self.current_epoch == epochs + 1:
          current_loss = estimated_remaining_time = remaining_epochs = -1
          message = "Training completed!"
      else:
          # Note: for GAN, current_loss will be a list of two numbers since generator and discriminator has two different losses.
          # In that case the first number shall always be generator loss and second be discriminator loss. 
          # But for other models like transformer, current_loss will be just on number.
          current_loss = self.current_training_loss # Note: current_loss might be a list(for GAN)
          self.passed_training_time += self.checkpoint_interval_seconds
          estimated_time_per_epoch = self.passed_training_time / self.current_epoch
          remaining_epochs = (epochs - self.current_epoch)
          estimated_remaining_time = remaining_epochs * estimated_time_per_epoch
          message = f"Current training_epoch: {self.current_epoch}. Training loss: {current_loss}. Estimated remaining time: {estimated_remaining_time}."
      # Send info to frontend.
      if self.messageSender is not None:
          self.messageSender.reportLoss(current_loss,remaining_epochs,estimated_remaining_time,message,self.passed_training_time)
      
      # Start another timer if necessary
      if self._timer_active and self.current_epoch <= epochs:
          self._start_timer()
          if not self._timer_active:  # the training stopped at this moment
              self.timer.cancel()
