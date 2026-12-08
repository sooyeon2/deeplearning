"""과제의 고정 데이터 분할과 샘플 순서."""
from dataclasses import dataclass
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass
class Data:
    train_x: torch.Tensor
    test_x: torch.Tensor
    train_y: torch.Tensor
    test_y: torch.Tensor
    train_indices: np.ndarray
    test_indices: np.ndarray


def prepare_data():
    digits = load_digits()
    indices = np.arange(len(digits.target))
    train, test = train_test_split(
        indices, train_size=1280, stratify=digits.target, random_state=42
    )
    x = torch.tensor(digits.data / 16.0, dtype=torch.float32)
    y = torch.tensor(digits.target, dtype=torch.long)
    return Data(x[train], x[test], y[train], y[test], train, test)
