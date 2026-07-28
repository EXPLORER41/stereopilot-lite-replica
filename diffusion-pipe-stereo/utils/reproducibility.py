import random

import numpy as np
import torch


def seed_experiment(config, rank):
    """Seed framework RNGs only when the experiment explicitly requests it."""
    if 'seed' not in config:
        return None

    experiment_seed = int(config['seed'])
    rank_seed = experiment_seed + int(rank)
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    torch.cuda.manual_seed_all(rank_seed)
    return experiment_seed, rank_seed
