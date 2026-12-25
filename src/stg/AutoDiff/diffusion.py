import functools
import torch
import torch.nn as nn
import numpy as np
from tqdm import trange
import random
from tqdm.auto import trange as auto_trange
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from scipy import integrate
import tqdm

# device = 'cuda'  #@param ['cuda', 'cpu'] {'type':'string'}  # Commented out - device should be passed as parameter
# torch.cuda.empty_cache()  # Don't automatically empty cache

# f(x,t)
def drift_coeff(x, t, beta_1, beta_0):
   t = torch.tensor(t)
   beta_t = beta_0 + t * (beta_1 - beta_0)
   drift = -0.5 * beta_t * x
   return drift

# g(t)
def diffusion_coeff(t, beta_1, beta_0):
    t = torch.tensor(t)
    beta_t = beta_0 + t * (beta_1 - beta_0)
    diffusion = torch.sqrt(beta_t)
    return diffusion

def marginal_prob_mean(x, t, beta_1, beta_0):
  #x = x.to(device)
  t = torch.tensor(t)
  log_mean_coeff = -0.25 * t ** 2 * (beta_1 - beta_0) - 0.5 * t * beta_0
  mean = torch.exp(log_mean_coeff)[:, None] * x
  return mean

def marginal_prob_std(t, beta_1, beta_0):
  t = torch.tensor(t)
  log_mean_coeff = -0.25 * t ** 2 * (beta_1 - beta_0) - 0.5 * t * beta_0
  std = 1 - torch.exp(2. * log_mean_coeff)
  return torch.sqrt(std)


drift_coeff_fn = functools.partial(drift_coeff, beta_1=20, beta_0=0.1)
diffusion_coeff_fn = functools.partial(diffusion_coeff, beta_1=20, beta_0=0.1)
marginal_prob_mean_fn = functools.partial(marginal_prob_mean, beta_1=20, beta_0=0.1)
marginal_prob_std_fn = functools.partial(marginal_prob_std, beta_1=20, beta_0=0.1)

def min_max_scaling(factor, scale=(0, 1)):

  std = (factor - factor.min()) / (factor.max() - factor.min())
  new_min = torch.tensor(scale[0])
  new_max = torch.tensor(scale[1])
  return std * (new_max - new_min) + new_min


def compute_v(ll, alpha, beta):

  v = -torch.ones(ll.shape).to(ll.device)
  v[torch.gt(ll, beta)] = torch.tensor(0., device=v.device)
  v[torch.le(ll, alpha)] = torch.tensor(1., device=v.device)

  if ll[torch.eq(v, -1)].shape[0] !=0 and ll[torch.eq(v, -1)].shape[0] !=1 :
        v[torch.eq(v, -1)] = min_max_scaling(ll[torch.eq(v, -1)], scale=(1, 0)).to(v.device)
  else:
        v[torch.eq(v, -1)] = torch.tensor(0.5, device=v.device)
  return v




class ConcatSquash(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear_h = nn.Linear(input_dim, output_dim)
        self.hyper_bias = nn.Linear(1, output_dim, bias=False)
        self.hyper_gate = nn.Linear(1, output_dim, bias=False)

    def forward(self, x, t):
        return self.linear_h(x) * torch.sigmoid(self.hyper_bias(t.view(-1,1)) + self.hyper_gate(t.view(-1,1)))

class TabNetwork(nn.Module):
    def __init__(self, hidden_dims, converted_table_dim):
        super().__init__()
        
        self.hidden_dims = hidden_dims
        self.converted_table_dim = converted_table_dim
        
        modules = []                                                            
        dim = self.converted_table_dim                                              
        
        for item in list(self.hidden_dims):                                          
          modules.append(ConcatSquash(dim, dim + item))                           
          dim = dim + item                                                           
          modules.append(nn.ELU())                                             

        modules.append(nn.Linear(dim, self.converted_table_dim))                     
        self.all_modules = nn.ModuleList(modules)                              
        self.marginal_prob_std_fn = marginal_prob_std_fn

    def forward(self, x, t):
        modules = self.all_modules
        temb = x; time = t;
        m_idx = 0
        
        for _ in range(len(self.hidden_dims)):
            temb1 = modules[m_idx](x=temb, t=time)
            m_idx += 1
            temb = modules[m_idx](temb1)
            m_idx += 1
            
        h = modules[m_idx](temb)
        score_net = h/self.marginal_prob_std_fn(t)[:,None]
            
        return score_net
    

def Euler_Maruyama_sampling(model, T, N, P, device):
    time_steps = torch.linspace(1., 1e-5, T) 
    step_size = time_steps[0] - time_steps[1] 

    Gen_data = torch.empty(N, P)

    init_x = torch.randn(N, P)
    X = init_x.to(device)
    
    tqdm_epoch = trange(T)
    
    with torch.no_grad():
        for epoch in tqdm_epoch:
            time_step = time_steps[epoch].unsqueeze(0).to(device)

            # Predictor step (Euler-Maruyama)
            f = drift_coeff_fn(X, time_step).to(device)
            g = diffusion_coeff_fn(time_step).to(device)
            X = X - ( f - (g**2) * ( model(X, time_step) )  ) * step_size.to(device) + torch.sqrt(step_size).to(device)*g*torch.randn_like(X).to(device)
            tqdm_epoch.set_description('Diffusion Level: {:5f}'.format(epoch))

    Gen_data = X.cpu()
    
    return Gen_data

###############################################################################################################################################

def prob_flow(score, T, N, P, device):
    init_x = torch.randn(N, P, device=device)
    
    time = np.linspace(1., 1e-5, T) 
    shape = init_x.shape

    def score_eval_wrapper(sample, time_steps):
        """A wrapper of the score-based model for use by the ODE solver."""
        shape = sample.shape
        sample = torch.tensor(sample, device=device, dtype=torch.float32).reshape(shape)
        time_steps = torch.tensor(time_steps, device=device, dtype=torch.float32).reshape((sample.shape[0], ))    
        with torch.no_grad():
          score_wrap = score(sample, time_steps)
        return score_wrap.cpu().numpy().reshape((-1,)).astype(np.float64)

    def ode_func(t, x):
        """The ODE function for use by the ODE solver."""
        time_steps = np.ones((shape[0],)) * t

        t = torch.tensor(t).to(device)
        x = torch.tensor(x).to(device)
        f = drift_coeff_fn(x, t).cpu().numpy().reshape((-1,))
        g = diffusion_coeff_fn(t).cpu().numpy()
        
        x = x.reshape(shape)
        return  f - 0.5 * (g**2) * score_eval_wrapper(x, time_steps)

    res = integrate.solve_ivp(ode_func, (1., 1e-5), init_x.reshape(-1).cpu().numpy(), t_eval = time, rtol=1e-5, atol=1e-5, method='RK45')  
    x = torch.tensor(res.y[:, -1], device=device).reshape(shape)
    
    return x.float().cpu()
