"""같은 학습 루프로 배치 크기와 갱신 간격만 비교한다."""
from dataclasses import dataclass
import torch
from torch import nn
from .model import fresh_model


@dataclass
class TrainResult:
    model: nn.Module
    steps: int
    first32: torch.Tensor
    epoch_losses: list


def train(x, y, state, micro_batch_size, accumulation_steps, epochs=5):
    if micro_batch_size < 1 or accumulation_steps < 1 or epochs < 1:
        raise ValueError('배치 크기, 누적 횟수, 에포크는 양수여야 합니다.')
    group_size = micro_batch_size * accumulation_steps
    if len(x) < 32 or 32 % group_size:
        raise ValueError('첫 32장 직후 측정을 위해 갱신 묶음 크기는 32의 약수여야 합니다.')
    if len(x) != len(y):
        raise ValueError('입력과 레이블 수가 다릅니다.')
    model = fresh_model(state)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0)
    criterion = nn.CrossEntropyLoss(reduction='mean')
    steps, first32, losses = 0, None, []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for start in range(0, len(x), group_size):
            end = min(start + group_size, len(x))
            optimizer.zero_grad(set_to_none=True)
            for pos in range(start, end, micro_batch_size):
                stop = min(pos + micro_batch_size, end)
                loss = criterion(model(x[pos:stop]), y[pos:stop])
                # 같은 크기 묶음이면 C는 /4, 4장 조건은 /8이 된다.
                (loss * ((stop - pos) / (end - start))).backward()
                total_loss += loss.item() * (stop - pos)
            optimizer.step()
            steps += 1
            if epoch == 0 and end == 32:
                first32 = model[0].weight.detach().clone()
        losses.append(total_loss / len(x))
    if first32 is None:
        raise RuntimeError('첫 32장 가중치를 저장하지 못했습니다.')
    return TrainResult(model, steps, first32, losses)
