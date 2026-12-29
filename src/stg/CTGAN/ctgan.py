from .models import Discriminator, Generator, Residual
from .data_sampler import DataSampler
from .model_format import ModelFormat, ModelFormatMixin

import numpy as np
import torch
from torch import optim
import pandas as pd

from torch.nn import functional
from torch.utils.data import DataLoader

import warnings
import time
import logging

from packaging import version


from .. import model_file
from ..base import BaseSynthesizer, SimpleTensorDataset
from ..run_metrics import weight_norm
from ..training import EarlyStopping, TrainingProgress, setting_alias

class TransformerInfo:
    def __init__(self,is_categorical, output_width) -> None:
        self.is_categorical = is_categorical
        self.output_width = output_width
        self.is_continuous = (not is_categorical)

class TableTransformerInfo:
    def __init__(self,transform_info) -> None:
        column_ranges_in_transformed = transform_info
        self.transformers = []
        self.output_width = 0
        for col_name, elements in column_ranges_in_transformed.items():
            is_categorical = elements['original_dtype'] == 'categorical'
            st,ed = elements['start_idx'], elements['end_idx']
            self.transformers.append(TransformerInfo(is_categorical, ed-st))
            self.output_width += ed-st

class CTGAN(ModelFormatMixin, BaseSynthesizer):
  """
  This model applies conditional generation and model-specific regularization to generated dataset with both categorical and continous columns. Implementation based on: https://github.com/sdv-dev/CTGAN/blob/main/ctgan/synthesizers/ctgan.py
  """
  # Old attribute names. The values live in self.train_settings.
  _batch_size = setting_alias("batch_size")
  _patience = setting_alias("patience")
  _min_epochs = setting_alias("min_epochs")

  def __init__(self, data_info=None, embedding_dim=128, generator_dim=(256,256), discriminator_dim=(256,256), generator_lr=0.0002, generator_decay=0.000001, discriminator_lr=0.0002, discriminator_decay=0.000001, batch_size=150, discriminator_steps=1, verbose=True, epochs=100, pac=5, patience=15, min_epochs=10, checkpoint_interval_seconds=None,**kwarg):
    BaseSynthesizer.__init__(self, data_info=data_info, checkpoint_interval_seconds=checkpoint_interval_seconds, epochs=epochs, **kwarg)
    self.model_loaded = False
    self._epochs = epochs
    #print(f"CTGAN epochs:{epochs}")
    
    # Initialize transformer if data_info is provided
    if data_info is not None:
        self._transformer = TableTransformerInfo(data_info['transform_info'])
    else:
        self._transformer = None
    #print("CTGAN transformer output width: ",self._transformer.output_width)
    #for t in self._transformer.transformers:
    #    print(t.output_width,t.is_categorical)

    # Initialization from original CTGAN
    assert batch_size % 2 == 0
    self._embedding_dim = embedding_dim
    self._generator_dim = generator_dim
    self._discriminator_dim = discriminator_dim

    self._generator_lr = generator_lr
    self._generator_decay = generator_decay
    self._discriminator_lr = discriminator_lr
    self._discriminator_decay = discriminator_decay

    self._discriminator_steps = discriminator_steps
    self._verbose = verbose
    self.pac = pac
    # CTGAN has 2 optimizers, so it keeps generator_lr and discriminator_lr of its own.
    self.train_settings.update(epochs=epochs, batch_size=batch_size,
                               patience=patience, min_epochs=min_epochs)

    self._data_sampler = None
    self._generator = None
    self._logger = logging.getLogger(__name__)
  
  def _train(
        self,
        train_dataloader
    ):
    """
        Trains the synthesizer model.

        This method initializes threading and sets the device for the model before beginning the training process. 
        It transforms the data and initializes the model. Training is conducted over several epochs, during which
        data is sampled and used to update the discriminator and generator in the GAN model.

        Args:
            train_dataloader (torch.dataloader): The training data to be used for model training.
            categorical_columns (list of str, optional): The list of categorical columns in the data.
            ordinal_columns (list of str, optional): The list of ordinal columns in the data.
            update_epsilon (float, optional): Epsilon value for differential privacy. If set, the method uses differentially private SGD.
            transformer (Transformer, optional): A transformer object to handle data transformations. If None, a new transformer is created.
            continuous_columns (list of str, optional): The list of continuous columns in the data.
            preprocessor_eps (float, optional): Privacy budget allocated for the transformation process. Default is 0.0.
            nullable (bool, optional): Flag to indicate whether the transformation process can handle null/none values. Default is False.

        Raises:
            ValueError: If NaN values are encountered in the transformed data.

        Returns:
            None
    """

    epochs = self._epochs

    train_dataloader = self._to_model_format(train_dataloader, keep_format=self.model_loaded)
    if not self.model_loaded:
        self._transformer = TableTransformerInfo(self._format.transform_info)
    self.init_model(train_dataloader)
    if not self._data_sampler.has_rows:   # a loaded model
        self._data_sampler = DataSampler(train_dataloader, self._transformer.transformers)

    mean = torch.zeros(self._batch_size, self._embedding_dim, device=self._device)
    std = mean + 1

    steps_per_epoch = max(len(train_dataloader), 1)

    stopper = EarlyStopping(self._patience, self._min_epochs)
    progress = TrainingProgress(self, optimizers={"lr_g": self.optimizerG, "lr_d": self.optimizerD})

    for i in range(epochs):
        # Update the number of remaining epoch.
        # Needed for updating progress bar on website.
        self.current_epoch = i+1
        progress.start_epoch(i + 1)

        for id_ in range(steps_per_epoch):

            for n in range(self._discriminator_steps):
                #print(i, id_, n)
                fakez = torch.normal(mean=mean, std=std)

                condvec = self._data_sampler.sample_condvec(self._batch_size)
                #print("condvec sampled",condvec)

                if condvec is None:
                    c1, m1, col, opt = None, None, None, None
                    real = self._data_sampler.sample_data(self._batch_size, col, opt)
                    #print("Real data with condvec is None:", real.shape)
                else:
                    c1, m1, col, opt = condvec
                    c1 = torch.from_numpy(c1).to(self._device)
                    m1 = torch.from_numpy(m1).to(self._device)
                    fakez = torch.cat([fakez, c1], dim=1)

                    perm = np.arange(self._batch_size)
                    np.random.shuffle(perm)
                    #print("col and opt:",col[perm], opt[perm])
                    real = self._data_sampler.sample_data(
                        self._batch_size, col[perm], opt[perm])
                    c2 = c1[perm]

                #print("Fakez input shape:",fakez.shape)
                fake = self._generator(fakez)
                #print("Fake after generator:", fake.shape)
                fakeact = self._apply_activate(fake)
                #print("fakeact after generator:", fakeact.shape)

                real = torch.from_numpy(real.astype('float32')).to(self._device)

                if c1 is not None:
                    fake_cat = torch.cat([fakeact, c1], dim=1)
                    real_cat = torch.cat([real, c2], dim=1)
                else:
                    real_cat = real
                    fake_cat = fakeact
                y_fake = self.discriminator(fake_cat)
                y_real = self.discriminator(real_cat)

                pen = self.discriminator.calc_gradient_penalty(
                    real_cat, fake_cat, self._device, self.pac)
                loss_d = -(torch.mean(y_real) - torch.mean(y_fake))
                if torch.isnan(loss_d) or torch.isinf(loss_d):
                    self._logger.error(
                        "Invalid loss_d: y_real=%s y_fake=%s fake_cat=%s fake=%s fakez=%s",
                        -torch.mean(y_real), -torch.mean(y_fake), -torch.mean(fake_cat), -torch.mean(fake), -torch.mean(fakez)
                    )
                    raise ValueError("Invalid loss_d!!!")

                self.optimizerD.zero_grad()
                pen.backward(retain_graph=True)
                loss_d.backward()
                # clip_grad_norm_ returns the norm before the clip.
                grad_norm_d = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1)  # Clip gradients
                self.optimizerD.step()

            fakez = torch.normal(mean=mean, std=std)
            condvec = self._data_sampler.sample_condvec(self._batch_size)

            if condvec is None:
                c1, m1, col, opt = None, None, None, None
            else:
                c1, m1, col, opt = condvec
                c1 = torch.from_numpy(c1).to(self._device)
                m1 = torch.from_numpy(m1).to(self._device)
                fakez = torch.cat([fakez, c1], dim=1)

            fake = self._generator(fakez)
            fakeact = self._apply_activate(fake)

            if c1 is not None:
                y_fake = self.discriminator(torch.cat([fakeact, c1], dim=1))
            else:
                y_fake = self.discriminator(fakeact)

            if condvec is None:
                cross_entropy = 0
            else:
                cross_entropy = self._cond_loss(fake, c1, m1)

            loss_g = -torch.mean(y_fake) + cross_entropy
            if torch.isnan(loss_g) or torch.isinf(loss_g):
                self._logger.error(
                    "Invalid loss_g: y_fake=%s isnan(y_fake)=%s isnan(fakeact)=%s isnan(fake)=%s isnan(fakez)=%s cross_entropy=%s",
                    -torch.mean(y_fake), torch.isnan(y_fake).any(), torch.isnan(fakeact).any(), torch.isnan(fake).any(), torch.isnan(fakez).any(), cross_entropy
                )
                raise ValueError("Invalid loss_g!!!")

            self.optimizerG.zero_grad()
            loss_g.backward()
            grad_norm_g = torch.nn.utils.clip_grad_norm_(self._generator.parameters(), max_norm=1)  # Clip gradients
            self.optimizerG.step()

            progress.step(samples=self._batch_size,
                          loss_g=loss_g.detach(), loss_d=loss_d.detach(),
                          gradient_penalty=pen.detach(), cond_loss=cross_entropy,
                          grad_norm_g=grad_norm_g, grad_norm_d=grad_norm_d)

            
        self.training_loss = loss_g

        if self._verbose:
            self._logger.info(
                'Epoch %d, Loss G: %.4f, Loss D: %.4f',
                i + 1,
                float(loss_g.detach().cpu()),
                float(loss_d.detach().cpu()),
            )

        progress.end_epoch(loss_g=loss_g.detach(), loss_d=loss_d.detach(),
                           weight_norm_g=lambda: weight_norm(self._generator.parameters()),
                           weight_norm_d=lambda: weight_norm(self.discriminator.parameters()))

        # Early stopping on the generator loss of the last step
        if stopper.update(float(loss_g.detach().cpu())):
            self._logger.info(
                'CTGAN early stopping at epoch %d (patience=%d, best_loss_g=%.4f)',
                i + 1, self._patience, stopper.best,
            )
            break

  def generate(self, n, condition_column=None, condition_value=None):
        """
        Sample data similar to the training dfata.
        Choosing a condition_column and condition_value will increase the probability of the
        discrete condition_value happening in the condition_column.

        Args:
            n (int):
                Number of rows to sample.
            condition_column (string):
                Name of a discrete column.
            condition_value (string):
                Name of the category in the condition_column which we wish to increase the
                probability of happening.

        Returns:
            numpy.ndarray or pandas.DataFrame
        """
        st = time.time()
        if condition_column is not None and condition_value is not None:
            # Disable conditional generation function.
            raise NotImplementedError("Conditional generation in CTGAN has been disabled!")
        else:
            global_condition_vec = None

        steps = n // self._batch_size + 1
        data = []
        for i in range(steps):
            mean = torch.zeros(self._batch_size, self._embedding_dim, device=self._device)
            std = mean + 1
            fakez = torch.normal(mean=mean, std=std)

            if global_condition_vec is not None:
                condvec = global_condition_vec.copy()
            else:
                condvec = self._data_sampler.sample_original_condvec(self._batch_size)

            if condvec is None:
                pass
            else:
                c1 = condvec
                c1 = torch.from_numpy(c1).to(self._device)
                fakez = torch.cat([fakez, c1], dim=1)

            fake = self._generator(fakez)
            fakeact = self._apply_activate(fake)
            data.append(fakeact.detach().cpu()) # keep as tensor, not numpy

        data = torch.cat(data, axis=0)
        data = self._to_input_format(data[:n])

        ed = time.time()
        self._logger.debug("Sampling time: %.3fs", ed - st)
        return data

  def set_device(self, device=None):
        """Set the device and move models accordingly."""
        # Delegate to base for decision
        super().set_device(device)
        if self._generator is not None:
            self._generator.to(self._device)
        if hasattr(self, 'discriminator') and self.discriminator is not None:
            self.discriminator.to(self._device)
            
  def init_model(self, train_dataloader):
        """Initialize data sampler, generator and synthesizers."""
        if self.model_loaded:
          return

        # Allow no-op initialization for checkpoint load flows in tests/callers
        # that only need object scaffolding before `load_state`.
        if train_dataloader is None:
          return

        # Create transformer from data_info if needed
        if self._transformer is None and self.data_info is not None:
            self._transformer = TableTransformerInfo(self.data_info['transform_info'])
        
        self._data_sampler = DataSampler(
          train_dataloader,
          self._transformer.transformers,)

        data_dim = self._transformer.output_width
        self._logger.debug("CTGAN data_dim=%d", data_dim)

        self._generator = Generator(
          self._embedding_dim + self._data_sampler.dim_cond_vec(),
          self._generator_dim,
          data_dim
          ).to(self._device)

        self.discriminator = Discriminator(
          data_dim + self._data_sampler.dim_cond_vec(),
          self._discriminator_dim,
          pac=self.pac
          ).to(self._device)

        self.optimizerG = optim.Adam(
          self._generator.parameters(), lr=self._generator_lr, betas=(0.5, 0.9),
          weight_decay=self._generator_decay
         )

        self.optimizerD = optim.Adam(
          self.discriminator.parameters(), lr=self._discriminator_lr,
          betas=(0.5, 0.9), weight_decay=self._discriminator_decay
        )
        
        self.model_loaded=True
        
  @staticmethod
  def file_classes():
      """The classes that get_state() can hold (see model_file)."""
      from torch.utils.data import _utils, sampler

      # A file of an earlier version has the DataLoader with the training rows.
      return [TransformerInfo, DataSampler, ModelFormat, SimpleTensorDataset, DataLoader, sampler.BatchSampler,
              sampler.SequentialSampler, sampler.RandomSampler, _utils.collate.default_collate]

  def __getstate__(self):
      state = super().__getstate__()
      if state.get('_data_sampler') is not None:
          state['_data_sampler'] = state['_data_sampler'].without_rows()
      return state

  def __setstate__(self, state):
      super().__setstate__(state)
      if self._data_sampler is not None:
          self._data_sampler = self._data_sampler.without_rows()

  def get_state(self):
      """Write necessary model states into one dictionary."""
      state = {
        'data_sampler': self._data_sampler.without_rows(),   # no training rows
        'format': self._format,
        'generator': self._generator.state_dict(),
        'discriminator': self.discriminator.state_dict(),
        'optimizerG_state' : self.optimizerG.state_dict(),
        'optimizerD_state' : self.optimizerD.state_dict(),
       }
      return state
        
  def load_state(self, checkpoint):
      """Load state from checkpoint"""
      state = model_file.load(checkpoint, self.file_classes)

      if not hasattr(self, '_device'):
          self.set_device()
      
      self._format = state.get('format')  # An old checkpoint has no format.
      if self._format is not None:
          self._transformer = TableTransformerInfo(self._format.transform_info)
      data_dim = self._transformer.output_width
      
      if state['data_sampler'].has_rows:
          self._warn_old_file()
      self._data_sampler = state['data_sampler'].without_rows()

      self._generator = Generator(
          self._embedding_dim + self._data_sampler.dim_cond_vec(),
          self._generator_dim,
          data_dim
          ).to(self._device)

      self.discriminator = Discriminator(
          data_dim + self._data_sampler.dim_cond_vec(),
          self._discriminator_dim,
          pac=self.pac
          ).to(self._device)

      self.optimizerG = optim.Adam(
          self._generator.parameters(), lr=self._generator_lr, betas=(0.5, 0.9),
          weight_decay=self._generator_decay
         )

      self.optimizerD = optim.Adam(
          self.discriminator.parameters(), lr=self._discriminator_lr,
          betas=(0.5, 0.9), weight_decay=self._discriminator_decay
        )
      
      self._generator.load_state_dict(state['generator']) 
      self.discriminator.load_state_dict(state['discriminator']) 
      self.optimizerG.load_state_dict(state['optimizerG_state']) 
      self.optimizerD.load_state_dict(state['optimizerD_state']) 
      
      self.model_loaded = True


        


  @staticmethod
  def _gumbel_softmax(logits, tau=1, hard=False, eps=1e-10, dim=-1):
        """Deals with the instability of the gumbel_softmax for older versions of torch.

        For more details about the issue:
        https://drive.google.com/file/d/1AA5wPfZ1kquaRtVruCd6BiYZGcDeNxyP/view?usp=sharing
        Args:
            logits:
                […, num_features] unnormalized log probabilities
            tau:
                non-negative scalar temperature
            hard:
                if True, the returned samples will be discretized as one-hot vectors,
                but will be differentiated as if it is the soft sample in autograd
            dim (int):
                a dimension along which softmax will be computed. Default: -1.
        Returns:
            Sampled tensor of same shape as logits from the Gumbel-Softmax distribution.
        """
        if torch.isnan(logits).any():
            raise ValueError("gumbel_softmax logits input has NaN!!!!")
        if version.parse(torch.__version__) < version.parse("1.2.0"):
            logging.getLogger(__name__).debug("CTGAN: using compatibility gumbel_softmax path")
            for i in range(10):
                transformed = functional.gumbel_softmax(logits, tau=tau, hard=hard,
                                                        eps=eps, dim=dim)
                if not torch.isnan(transformed).any():
                    return transformed
            raise ValueError("gumbel_softmax returning NaN.")

        transformed = functional.gumbel_softmax(logits, tau=tau, hard=hard, eps=eps, dim=dim)
        if torch.isnan(transformed).any():
            warnings.warn("Nan found in gumbel_softmax! Standardizing logits.")
            logging.getLogger(__name__).debug(
                "gumbel_softmax NaN with logits stats: min=%s mean=%s max=%s tau=%s hard=%s eps=%s dim=%s",
                torch.min(logits), torch.mean(logits), torch.max(logits), tau, hard, eps, dim
            )
            standardized_logits = (logits - torch.min(logits)) / (torch.max(logits) - torch.min(logits))
            transformed = functional.gumbel_softmax(standardized_logits, tau=tau, hard=hard, eps=eps, dim=dim)
        if torch.isnan(transformed).any():
            raise ValueError("gumbel_softmax returning NaN.")
        return transformed

  def _apply_activate(self, data):
        """Apply proper activation function to the output of the generator."""
        data_t = []
        st = 0
        for transformer in self._transformer.transformers:
            if torch.isnan(data[:, st:(st + transformer.output_width)]).any():
                raise ValueError(f"Nan in {st}!")
            if transformer.is_continuous:
                ed = st + transformer.output_width
                transformed = torch.tanh(data[:, st:ed])
                data_t.append(transformed)
                st = ed
                if torch.isnan(transformed).any():
                    stt = 0
                    st_idx = ed-transformer.output_width
                    for transformer in self._transformer.transformers:
                        stt += transformer.output_width
                        logging.getLogger(__name__).debug("CTGAN activation position: %s", stt)
                    raise ValueError(f"Nan in transformed numerical {st_idx}")
            elif transformer.is_categorical:
                ed = st + transformer.output_width
                transformed = self._gumbel_softmax(data[:, st:ed], tau=0.2)
                data_t.append(transformed)
                st = ed

        return torch.cat(data_t, dim=1)

  def _cond_loss(self, data, c, m):
        """Compute the cross entropy loss on the fixed discrete column."""
        loss = []
        st = 0
        st_c = 0
        for t in self._transformer.transformers:
            if not t.is_categorical:
                # not discrete column
                st += t.output_width
            else:
                ed = st + t.output_width
                ed_c = st_c + t.output_width
                tmp = functional.cross_entropy(
                    data[:, st:ed],
                    torch.argmax(c[:, st_c:ed_c], dim=1),
                    reduction='none'
                )
                loss.append(tmp)
                st = ed
                st_c = ed_c

        loss = torch.stack(loss, dim=1)

        return (loss * m).sum() / data.size()[0]

  def decode_samples(self, samples):
    """Decode generated samples back to original DataFrame format"""
    # If BaseSynthesizer's encoders are available, use them for proper decoding
    if hasattr(self, 'encoders') and hasattr(self, 'feature_names') and self.encoders:
        # Use BaseSynthesizer's decode_samples method
        return BaseSynthesizer.decode_samples(self, samples)

    # Fallback: return generic DataFrame
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()

    # Generate column names based on the number of features
    n_features = samples.shape[1]
    column_names = [f'feature_{i}' for i in range(n_features)]

    return pd.DataFrame(samples, columns=column_names)
