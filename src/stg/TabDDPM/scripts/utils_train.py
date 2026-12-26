import numpy as np
from ..tab_ddpm.modules import MLPDiffusion, ResNetDiffusion

NUM_DTYPES = ['numerical', 'ordinal', 'continuous', 'datetime']


def table_layout(data_info, target=None):
    """Give the target and the sizes that the network needs, for train() and sample().

    A numeric target is one of the numeric features (the last one, see
    process_encoded_table). A categorical target is the condition, not a feature.

    :return: (target, number of numeric features, class count of each categorical feature)
    """
    transform_info = data_info['transform_info']
    if target is None:
        target = list(transform_info)[-1]
    num_numerical_features = sum(info['original_dtype'] in NUM_DTYPES for info in transform_info.values())
    category_sizes = [len(info['empirical_dist']) for column, info in transform_info.items()
                      if info['original_dtype'] not in NUM_DTYPES and column != target]
    return target, num_numerical_features, category_sizes


def get_model(
    model_name,
    model_params,
    n_num_features,
    category_sizes
): 
    print(model_name)
    if model_name == 'mlp':
        model = MLPDiffusion(**model_params)
    elif model_name == 'resnet':
        model = ResNetDiffusion(**model_params)
    else:
        raise "Unknown model!"
    return model

def update_ema(target_params, source_params, rate=0.999):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.
    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src.detach(), alpha=1 - rate)

def concat_y_to_X(X, y):
    if X is None:
        return y.reshape(-1, 1)
    return np.concatenate([y.reshape(-1, 1), X], axis=1)