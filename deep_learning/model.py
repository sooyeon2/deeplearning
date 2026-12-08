"""추가 층 없는 64 → 32 → 10 신경망."""
import torch
from torch import nn


def make_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def initial_state(seed=42):
    torch.manual_seed(seed)
    model = make_model()
    return {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}


def fresh_model(state):
    model = make_model()
    model.load_state_dict(state)
    return model
