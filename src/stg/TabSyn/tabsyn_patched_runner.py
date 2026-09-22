"""Run TabSyn main.py with patched compute_loss.

Called as a subprocess by TabSynFixed. Patches the compute_loss function
before running the TabSyn entry point.
"""
import sys
import os

# Ensure TabSyn source is on sys.path (cwd should be the TabSyn dir)
sys.path.insert(0, os.getcwd())

import argparse

# Parse the same args as TabSyn's main.py
parser = argparse.ArgumentParser()
parser.add_argument('--dataname', type=str, required=True)
parser.add_argument('--method', type=str, required=True)
parser.add_argument('--mode', type=str, required=True)
parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--save_path', type=str, default=None)
parser.add_argument('--steps', type=int, default=None)
parser.add_argument('--epoch', type=int, default=None)
parser.add_argument('--max_beta', type=float, default=1e-2)
parser.add_argument('--min_beta', type=float, default=1e-5)
parser.add_argument('--lambd', type=float, default=0.7)
args = parser.parse_args()

# Set device
if args.gpu != -1:
    import torch
    if torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    else:
        args.device = 'cpu'
else:
    args.device = 'cpu'

# Now run the appropriate TabSyn module
if args.method == 'vae' and args.mode == 'train':
    # Import and patch compute_loss
    import tabsyn.vae.main as vae_main
    import torch.nn as nn

    _original_compute_loss = vae_main.compute_loss

    def compute_loss_fixed(X_num, X_cat, Recon_X_num, Recon_X_cat, mu_z, logvar_z):
        """Patched compute_loss matching official TabSyn repo.

        Fixes vs the stg fork:
        1. NaN guard when d_numerical=0 (empty X_num)
        2. Uses Python scalars (0, not tensor) for ce_loss/acc init
           to avoid the aliasing bug where ce_loss += modifies mse_loss
        """
        ce_loss_fn = nn.CrossEntropyLoss()

        # Fix 1: NaN guard for empty numerical tensor
        if X_num.numel() > 0 and X_num.shape[1] > 0:
            mse_loss = (X_num - Recon_X_num).pow(2).mean()
        else:
            mse_loss = torch.tensor(0.0, device=mu_z.device, requires_grad=False)

        # Fix 2: Use Python scalars (matching official repo), NOT tensor aliases
        ce_loss = 0
        acc = 0
        total_num = 0

        for idx, x_cat in enumerate(Recon_X_cat):
            if x_cat is not None:
                ce_loss += ce_loss_fn(x_cat, X_cat[:, idx])
                x_hat = x_cat.argmax(dim=-1)
            acc += (x_hat == X_cat[:, idx]).float().sum()
            total_num += x_hat.shape[0]

        if len(Recon_X_cat) < 1:
            ce_loss = torch.tensor(0.0, device=mu_z.device)
            acc = torch.tensor(0.0, device=mu_z.device)
        else:
            ce_loss /= (idx + 1)
            acc /= total_num

        temp = 1 + logvar_z - mu_z.pow(2) - logvar_z.exp()
        loss_kld = -0.5 * torch.mean(temp.mean(-1).mean())

        return mse_loss, ce_loss, loss_kld, acc

    # Apply the patch
    vae_main.compute_loss = compute_loss_fixed
    # Verify patch applied
    print(f"[PATCH] compute_loss patched: {vae_main.compute_loss is compute_loss_fixed}", flush=True)
    print(f"[PATCH] X_num empty guard active", flush=True)
    vae_main.main(args)

elif args.method == 'tabsyn' and args.mode == 'train':
    import tabsyn.main as diff_main
    diff_main.main(args)

elif args.method == 'tabsyn' and args.mode == 'sample':
    import tabsyn.sample as sample_mod
    sample_mod.main(args)

else:
    raise ValueError(f"Unknown method/mode: {args.method}/{args.mode}")
