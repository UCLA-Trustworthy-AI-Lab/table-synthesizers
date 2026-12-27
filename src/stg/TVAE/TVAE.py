import logging
"""CLI."""
import numpy as np
import torch
from torch.nn import Linear, Module, Parameter, ReLU, Sequential
from torch.nn.functional import cross_entropy
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

import warnings
import time
import threading

from .. import model_file
from ..base import BaseSynthesizer
from ..CTGAN.model_format import ModelFormat, ModelFormatMixin
from ..run_metrics import grad_norm, weight_norm
from ..training import EarlyStopping, TrainingProgress, setting_alias


class Encoder(Module):
    """Encoder for the TVAE.

    Args:
        data_dim (int):
            Dimensions of the data.
        compress_dims (tuple or list of ints):
            Size of each hidden layer.
        embedding_dim (int):
            Size of the output vector.
    """

    def __init__(self, data_dim, compress_dims, embedding_dim):
        super(Encoder, self).__init__()
        dim = data_dim
        seq = []
        for item in list(compress_dims):
            seq += [
                Linear(dim, item),
                ReLU()
            ]
            dim = item

        self.seq = Sequential(*seq)
        self.fc1 = Linear(dim, embedding_dim)
        self.fc2 = Linear(dim, embedding_dim)

    def forward(self, input_):
        """Encode the passed `input_`."""
        feature = self.seq(input_)
        mu = self.fc1(feature)
        logvar = self.fc2(feature)
        std = torch.exp(0.5 * logvar)
        return mu, std, logvar


class Decoder(Module):
    """Decoder for the TVAE.

    Args:
        embedding_dim (int):
            Size of the input vector.
        decompress_dims (tuple or list of ints):
            Size of each hidden layer.
        data_dim (int):
            Dimensions of the data.
    """

    def __init__(self, embedding_dim, decompress_dims, data_dim):
        super(Decoder, self).__init__()
        dim = embedding_dim
        seq = []
        for item in list(decompress_dims):
            seq += [Linear(dim, item), ReLU()]
            dim = item

        seq.append(Linear(dim, data_dim))
        self.seq = Sequential(*seq)
        self.sigma = Parameter(torch.ones(data_dim) * 0.1)

    def forward(self, input_):
        """Decode the passed `input_`."""
        return self.seq(input_), self.sigma


class TransformerInfo:
    def __init__(self, is_categorical, output_width):
        self.is_categorical = is_categorical
        self.output_width = output_width
        self.is_continuous = not is_categorical

class TableTransformerInfo:
    def __init__(self, transform_info):
        self.transformers = []
        self.output_width = 0
        for col_name, elements in transform_info.items():
            is_categorical = elements['original_dtype'] == 'categorical'
            st, ed = elements['start_idx'], elements['end_idx']
            self.transformers.append(TransformerInfo(is_categorical, ed-st))
            self.output_width += ed-st

def _activate(recon_x, transformers):
    """The same functions as in the loss: tanh for a number, softmax for a category.

    A tanh of category logits is 1.0 for each large logit, so the best category is not clear.
    """
    out, st = [], 0
    for transformer in transformers:
        block = recon_x[:, st:st + transformer.output_width]
        out.append(torch.softmax(block, dim=1) if transformer.is_categorical else torch.tanh(block))
        st += transformer.output_width
    return torch.cat(out, dim=1)

def _loss_function(recon_x, x, sigmas, mu, logvar, transformers, factor):
    # Change output_info to transformers, which also contains type and dim information. 
    st = 0
    loss = []
    for transformer in transformers:
            if transformer.is_continuous:
                ed = st + transformer.output_width
                std = sigmas[st]
                eq = x[:, st] - torch.tanh(recon_x[:, st])
                loss.append((eq ** 2 / 2 / (std ** 2)).sum())
                loss.append(torch.log(std) * x.size()[0])
                st = ed
            elif transformer.is_categorical:
                ed = st + transformer.output_width
                loss.append(cross_entropy(
                    recon_x[:, st:ed], torch.argmax(x[:, st:ed], dim=-1), reduction='sum'))
                st = ed

    assert st == recon_x.size()[1]
    KLD = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())
    return sum(loss) * factor / x.size()[0], KLD / x.size()[0]

class TVAE(ModelFormatMixin, BaseSynthesizer):
  """
  """
  # Old attribute names. The values live in self.train_settings.
  batch_size = setting_alias("batch_size")
  learning_rate = setting_alias("learning_rate")
  l2scale = setting_alias("weight_decay")
  _patience = setting_alias("patience")
  _min_epochs = setting_alias("min_epochs")

  def __init__(self, data_info=None, embedding_dim=128,
        compress_dims=(128, 128),
        decompress_dims=(128, 128),
        l2scale=1e-5,
        batch_size=500,
        epochs=150,
        loss_factor=2,
        learning_rate=1e-3,
        patience=10,
        min_epochs=10,
        cuda=True,
        checkpoint_interval_seconds=None,
        **kwargs):
    BaseSynthesizer.__init__(self, data_info=data_info, checkpoint_interval_seconds=checkpoint_interval_seconds, epochs=epochs, **kwargs)
    self.embedding_dim = embedding_dim
    self.compress_dims = compress_dims
    self.decompress_dims = decompress_dims

    self.loss_factor = loss_factor
    self.train_settings.update(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                               weight_decay=l2scale, patience=patience, min_epochs=min_epochs)

    # Set device once: respect cuda flag, with auto-detection fallback
    if cuda and torch.cuda.is_available():
        self.set_device(torch.device("cuda"))
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        self.set_device(torch.device("mps"))
    else:
        self.set_device(torch.device("cpu"))
        
    # Initialize transformer if data_info is provided
    if data_info is not None:
        self._transformer = TableTransformerInfo(data_info['transform_info'])
    else:
        self._transformer = None
  
  def _train(self, train_dataloader):
    """Train the TVAE model using tensor data from dataloader"""
    logging.getLogger(__name__).debug("TVAE device: %s", str(self._device))
    
    train_dataloader = self._to_model_format(train_dataloader, keep_format=self.model_loaded)
    if not self.model_loaded:
        self._transformer = TableTransformerInfo(self._format.transform_info)
    self.init_model(train_dataloader)
    
    self.encoder.to(self._device)
    self.decoder.to(self._device)
    
    log_interval = max(1, self._epochs // 10)

    stopper = EarlyStopping(self._patience, self._min_epochs)
    progress = TrainingProgress(self, optimizers={"lr": self.optimizerAE})
    params = list(self.encoder.parameters()) + list(self.decoder.parameters())

    for i in range(self._epochs):
        self.current_epoch = i + 1
        progress.start_epoch(i + 1)
        if i % log_interval == 0:
            logging.getLogger(__name__).info("TVAE epoch %d/%d", i + 1, self._epochs)

        epoch_loss = 0.0
        n_batches = 0
        for id_, data in enumerate(train_dataloader):
            self.optimizerAE.zero_grad()
            real = data.to(self._device)
            mu, std, logvar = self.encoder(real)
            eps = torch.randn_like(std)
            emb = eps * std + mu
            rec, sigmas = self.decoder(emb)
            loss_1, loss_2 = _loss_function(
                rec, real, sigmas, mu, logvar,
                self._transformer.transformers, self.loss_factor
            )
            loss = loss_1 + loss_2
            loss.backward()
            self.optimizerAE.step()
            self.decoder.sigma.data.clamp_(0.01, 1.0)

            # optimizer.step() does not change the gradients, so the norm is the same here.
            progress.step(samples=real.shape[0], loss=loss.detach(),
                          loss_reconstruction=loss_1.detach(), loss_kl=loss_2.detach(),
                          grad_norm=lambda: grad_norm(params))

            self.current_training_loss = loss.item()
            epoch_loss += loss.item()
            n_batches += 1

        # Early stopping on epoch-average loss
        avg_loss = epoch_loss / max(n_batches, 1)
        progress.end_epoch(loss=avg_loss, weight_norm=lambda: weight_norm(params))
        if stopper.update(avg_loss):
            logging.getLogger(__name__).info(
                'TVAE early stopping at epoch %d (patience=%d, best_loss=%.4f)',
                i + 1, self._patience, stopper.best,
            )
            break


  def _generate(self, n, condition=None):
        """Sample data similar to the training data.

        Args:
            n (int): Number of rows to sample.
            condition: Ignored for TVAE (not supported)

        Returns:
            torch.Tensor: Generated synthetic data
        """
        st = time.time()

        self.decoder.eval()

        steps = n // self.batch_size + 1
        data = []
        with torch.no_grad():
            for _ in range(steps):
                mean = torch.zeros(self.batch_size, self.embedding_dim)
                std = mean + 1
                noise = torch.normal(mean=mean, std=std).to(self._device)
                fake, sigmas = self.decoder(noise)
                fake = _activate(fake, self._transformer.transformers)
                data.append(fake.cpu())

        self.decoder.train()

        data = torch.cat(data, dim=0)
        data = self._to_input_format(data[:n])

        ed = time.time()
        logging.getLogger(__name__).debug("TVAE sampling time: %.3fs", ed - st)
        return data

  def init_model(self, train_dataloader):
        """Initialize data sampler, generator and synthesizers."""
        if self.model_loaded:
          return
        
        # Create transformer from data_info if needed
        if self._transformer is None and self.data_info is not None:
            self._transformer = TableTransformerInfo(self.data_info['transform_info'])
        
        data_dim = self._transformer.output_width
        self.encoder = Encoder(data_dim, self.compress_dims, self.embedding_dim).to(self._device)
        self.decoder = Decoder(self.embedding_dim, self.decompress_dims, data_dim).to(self._device)
        self.optimizerAE = Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.learning_rate,
            weight_decay=self.l2scale)

        self.model_loaded=True
        
  @staticmethod
  def file_classes():
      """The classes that get_state() can hold (see model_file)."""
      return [TableTransformerInfo, TransformerInfo, ModelFormat]

  def get_state(self):
      """Write necessary model states into one dictionary."""
      state = {
        'transformer':self._transformer,
        'format': self._format,
        'encoder': self.encoder.state_dict(),
        'decoder': self.decoder.state_dict(),
        'optimizerAE' : self.optimizerAE.state_dict(),
       }
      return state
        
  def load_state(self, checkpoint):
      """Load state from a file path or dictionary"""
      state = model_file.load(checkpoint, self.file_classes)
      
      self._transformer = state['transformer']
      self._format = state.get('format')  # An old checkpoint has no format.
      data_dim = self._transformer.output_width
      self.encoder = Encoder(data_dim, self.compress_dims, self.embedding_dim).to(self._device)
      self.decoder = Decoder(self.embedding_dim, self.decompress_dims, data_dim).to(self._device)
      self.optimizerAE = Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.learning_rate,
            weight_decay=self.l2scale)
      
      self.encoder.load_state_dict(state['encoder'])
      self.decoder.load_state_dict(state['decoder'])
      self.optimizerAE.load_state_dict(state['optimizerAE'])

      self.model_loaded = True
