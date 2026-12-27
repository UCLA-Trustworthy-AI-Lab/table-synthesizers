"""Send the metrics of a run to Weights & Biases, if the user asks for it (#60).

The files in the run folder are always the record. This is an optional copy of them, and it
runs at the end of the run. Set STG_WANDB=1 or use main.py --with-wandb. A WANDB_API_KEY
alone sends nothing, because W&B is an external service.

W&B gets the training rows, the system rows and the run config. It gets no table rows, no
source code, no console output, and no host or git data.
"""

import logging
import os
import tempfile

from .storage import env_secret

logger = logging.getLogger(__name__)
_OFFLINE = ("offline", "disabled")
_NOT_METRICS = ("time", "event")   # text, or the same for each row


def enabled(env=None, flag=False):
    env = os.environ if env is None else env
    value = env.get("STG_WANDB") or "0"
    if value not in ("0", "1"):
        raise ValueError(f"STG_WANDB must be 0 or 1, not {value!r}.")
    return bool(flag) or value == "1"


def _offline(env):
    return env.get("WANDB_MODE", "").lower() in _OFFLINE


def check(env=None):
    """Find a missing package or key before the training, and not hours later."""
    env = os.environ if env is None else env
    try:
        import wandb  # noqa: F401
    except ImportError as error:
        raise ImportError('The W&B export needs wandb. Install it with: '
                          'pip install "table-synthesizers[wandb]"') from error
    if not _offline(env) and not env_secret("WANDB_API_KEY", env):
        raise ValueError("The W&B export needs WANDB_API_KEY, or WANDB_API_KEY_FILE for a secret file. "
                         "Set WANDB_MODE=offline to write the W&B files with no network.")


def _rows(recorder):
    for group, rows in (("train", recorder.train), ("system", recorder.system)):
        for row in rows:
            yield {f"{group}/{k}": v for k, v in row.items() if v is not None and k not in _NOT_METRICS}


def export(recorder, run_id, model, config, ok, env=None):
    """Send one finished or failed run. An error of W&B is a warning: the run itself is complete."""
    env = os.environ if env is None else env
    try:
        import wandb

        settings = wandb.Settings(
            api_key=None if _offline(env) else env_secret("WANDB_API_KEY", env),
            console="off", save_code=False, disable_code=True, disable_git=True,
            host="stg",
            x_disable_meta=True, x_disable_stats=True, x_save_requirements=False, init_timeout=60, finish_timeout=600)
        with tempfile.TemporaryDirectory(prefix="stg_wandb_") as temp:
            # Offline files must stay, so that the user can send them later with `wandb sync`.
            folder = env.get("WANDB_DIR") or (os.getcwd() if _offline(env) else temp)
            run = wandb.init(project=env.get("WANDB_PROJECT") or "table-synthesizers", name=run_id,
                             tags=[model], config=dict(config), dir=folder, settings=settings)
            try:
                for group in ("train", "system"):
                    run.define_metric(f"{group}/*", step_metric=f"{group}/elapsed_s")
                for row in _rows(recorder):
                    run.log(row)
            finally:
                run.finish(exit_code=0 if ok else 1)
        logger.info("W&B export done for run %s", run_id)
    except Exception as error:
        logger.warning("The W&B export failed. The files in the run folder are complete. %s: %s",
                       type(error).__name__, error)
