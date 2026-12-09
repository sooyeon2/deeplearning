"""공통 테스트 데이터 평가."""
import torch


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        predictions = model(x).argmax(dim=1)
        correct = int((predictions == y).sum().item())
    return {'correct': correct, 'total': len(y), 'accuracy': correct / len(y)}
