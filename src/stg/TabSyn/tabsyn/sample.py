import pandas as pd
import torch

import argparse
import warnings
import time

from .model import MLPDiffusion, Model
from .latent_utils import get_sampling_inputs, recover_data, split_num_cat_target
from .diffusion_utils import sample

warnings.filterwarnings('ignore')

MAX_BATCH = 10000   # limits the memory, if the user asks for many rows


def main(args):
    dataname = args.dataname
    device = args.device
    steps = args.steps
    save_path = args.save_path

    # stg: upstream reads the latent codes of all training rows here, and fits the conversion on the rows again
    inputs, ckpt_path, info = get_sampling_inputs(args)
    num_inverse, cat_inverse = inputs['num_inverse'], inputs['cat_inverse']
    mean = torch.tensor(inputs['mean'])
    in_dim = len(mean)

    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    
    model = Model(denoise_fn = denoise_fn, hid_dim = in_dim).to(device)

    model.load_state_dict(torch.load(f'{ckpt_path}/model.pt', map_location=device, weights_only=True))

    '''
        Generating samples    
    '''
    start_time = time.time()

    # The first batch always has the size of the training part (90% of the table), so its rows do
    # not depend on the number of rows that the user asks for. More batches follow if necessary.
    first = inputs['rows']
    num_samples = args.num_samples or first
    tables, done = [], 0
    while done < num_samples:
        size = min(num_samples - done, max(first, MAX_BATCH)) if tables else first
        x_next = sample(model.denoise_fn_D, size, in_dim)
        x_next = x_next * 2 + mean.to(device)

        syn_data = x_next.float().cpu().numpy()
        syn_num, syn_cat, syn_target = split_num_cat_target(syn_data, info, num_inverse, cat_inverse, args.device)
        tables.append(recover_data(syn_num, syn_cat, syn_target, info))
        done += size
    syn_df = pd.concat(tables, ignore_index=True).head(num_samples)

    idx_name_mapping = info['idx_name_mapping']
    idx_name_mapping = {int(key): value for key, value in idx_name_mapping.items()}

    syn_df.rename(columns = idx_name_mapping, inplace=True)
    syn_df.to_csv(save_path, index = False)
    
    end_time = time.time()
    print('Time:', end_time - start_time)

    print('Saving sampled data to {}'.format(save_path))

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Generation')

    parser.add_argument('--dataname', type=str, default='adult', help='Name of dataset.')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index.')
    parser.add_argument('--epoch', type=int, default=None, help='Epoch.')
    parser.add_argument('--steps', type=int, default=None, help='Number of function evaluations.')
    parser.add_argument('--num-samples', type=int, default=None, help='Number of rows. Default: as the training part.')

    args = parser.parse_args()

    # check cuda
    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    else:
        args.device = 'cpu'
