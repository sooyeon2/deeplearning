"""python -m deep_learning.run --experiment basic 또는 four-image."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from zoneinfo import ZoneInfo
import numpy as np
import torch
from .data import prepare_data
from .engine import train
from .evaluate import evaluate
from .model import initial_state

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'outputs/deep-learning'
SEED = 42


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def metadata(data, state):
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True)
    return {
        'started_at': now(), 'python': platform.python_version(),
        'platform': platform.platform(), 'device': 'cpu', 'dtype': 'float32',
        'threads': 1, 'model_seed': SEED, 'split_seed': 42, 'shuffle': False,
        'epochs': 5, 'train_size': len(data.train_y), 'test_size': len(data.test_y),
        'learning_rate': 0.1, 'momentum': 0, 'loss_reduction': 'mean',
        'versions': {p: importlib.metadata.version(p) for p in ('torch', 'scikit-learn', 'numpy')},
        'source_commit': commit.stdout.strip() if commit.returncode == 0 else None,
        'source_dirty': bool(dirty.stdout.strip()), 'initial_state_sha256': digest(state),
        'train_indices_sha256': hashlib.sha256(data.train_indices.tobytes()).hexdigest(),
        'first32_indices': data.train_indices[:32].tolist(),
    }


def write_csv(out, results):
    with (out / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'max_weight_diff_vs_A', 'steps', 'correct', 'total', 'accuracy'])
        for name, result in results['methods'].items():
            writer.writerow([name, f"{result['max_weight_diff_vs_A']:.9e}", result['steps'], result['correct'], result['total'], f"{result['accuracy']:.9f}"])
        if 'four_image' in results:
            r = results['four_image']
            writer.writerow(['four_image_first32', f"{r['max_weight_diff_vs_A']:.9e}", r['steps'], '', '', ''])


def basic(out):
    data = prepare_data()
    state = initial_state(SEED)
    meta = metadata(data, state)
    dump(out / 'prediction.json', {'recorded_at': now(), 'basic': 'C가 A에 가장 가까울 것으로 예상한다. A/C 200회, B 800회 갱신을 예상한다.'})
    torch.save(state, out / 'initial_state.pt')
    np.savez(out / 'split_indices.npz', train=data.train_indices, test=data.test_indices)
    results = {'methods': {}}
    weights = {}
    for name, micro, accumulation in [('A', 32, 1), ('B', 8, 1), ('C', 8, 4)]:
        result = train(data.train_x, data.train_y, state, micro, accumulation)
        weights[name] = result.first32
        diff = float((weights['A'] - result.first32).abs().max().item())
        measured = evaluate(result.model, data.test_x, data.test_y)
        results['methods'][name] = {**measured, 'steps': result.steps, 'max_weight_diff_vs_A': diff, 'epoch_losses': result.epoch_losses}
        assert result.steps == (800 if name == 'B' else 200)
        print(f"{name}: 차이={diff:.9e}, 갱신={result.steps}, 정답={measured['correct']}/517, 정확도={measured['accuracy']:.4%}")
    # 기본 실험을 다시 하면 예전 4장 결과를 버려 다른 실행과 섞이지 않게 한다.
    torch.save(weights, out / 'first32_weights.pt')
    meta['completed_at'] = now()
    dump(out / 'run_metadata.json', meta)
    dump(out / 'results.json', results)
    write_csv(out, results)


def four_image(out):
    if not (out / 'results.json').exists():
        raise ValueError('먼저 basic 실험을 실행하세요.')
    results = json.loads((out / 'results.json').read_text())
    meta = json.loads((out / 'run_metadata.json').read_text())
    data = prepare_data()
    state = torch.load(out / 'initial_state.pt', map_location='cpu', weights_only=True)
    current = metadata(data, state)
    for key in ('initial_state_sha256', 'train_indices_sha256', 'versions', 'dtype', 'threads'):
        if current[key] != meta[key]:
            raise ValueError(f'기본 실험과 환경/자료가 다릅니다: {key}. basic부터 다시 실행하세요.')
    prediction = json.loads((out / 'prediction.json').read_text())
    prediction['four_image'] = {'recorded_at': now(), 'prediction': '4장씩 8묶음, 각 평균 손실 /8, 갱신 1회. A의 첫 갱신과 거의 같을 것으로 예상한다.'}
    dump(out / 'prediction.json', prediction)
    print(prediction['four_image']['prediction'])
    weights = torch.load(out / 'first32_weights.pt', map_location='cpu', weights_only=True)
    result = train(data.train_x[:32], data.train_y[:32], state, 4, 8, epochs=1)
    diff = float((weights['A'] - result.first32).abs().max().item())
    assert result.steps == 1
    weights['four_image'] = result.first32
    results['four_image'] = {'steps': result.steps, 'max_weight_diff_vs_A': diff, 'samples': 32}
    meta['four_image_completed_at'] = now()
    torch.save(weights, out / 'first32_weights.pt')
    dump(out / 'results.json', results)
    dump(out / 'run_metadata.json', meta)
    write_csv(out, results)
    print(f'4장 조건: 차이={diff:.9e}, 갱신={result.steps}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['basic', 'four-image'], required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    (basic if args.experiment == 'basic' else four_image)(args.output)


if __name__ == '__main__':
    main()
