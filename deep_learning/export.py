"""실측 결과를 선택한 작업 폴더의 중앙 문서에 반영한다."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .run import DEFAULT_OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, required=True,
                        help='docs/STATE.md 및 scripts/docs.py가 있는 폴더')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    r = json.loads((args.output / 'results.json').read_text())
    changes = {}
    for name in ('A', 'B', 'C'):
        m = r['methods'][name]
        if m['steps'] != (800 if name == 'B' else 200) or m['total'] != 517:
            raise ValueError('과제의 갱신 횟수 또는 테스트 개수와 다릅니다.')
        if not 0 <= m['correct'] <= 517 or m['accuracy'] != m['correct'] / 517:
            raise ValueError('정답 수와 정확도가 맞지 않습니다.')
        for field, value in [(f'{name.lower()}_steps', m['steps']),
                             (f'{name.lower()}_test_correct', m['correct']),
                             (f'{name.lower()}_accuracy', m['accuracy'])]:
            changes['deep_learning.results.' + field] = value
    changes['deep_learning.results.a_b_max_weight_diff'] = r['methods']['B']['max_weight_diff_vs_A']
    changes['deep_learning.results.a_c_max_weight_diff'] = r['methods']['C']['max_weight_diff_vs_A']
    changes['deep_learning.status.implementation'] = 'done'
    changes['deep_learning.status.basic_experiment'] = 'done'
    if 'four_image' in r:
        four = r['four_image']
        if four['steps'] != 1 or four['samples'] != 32:
            raise ValueError('4장 조건의 실행 범위가 맞지 않습니다.')
        changes['deep_learning.results.four_image_steps'] = four['steps']
        changes['deep_learning.results.four_image_max_weight_diff'] = four['max_weight_diff_vs_A']
        changes['deep_learning.status.four_image_experiment'] = 'done'
    else:
        changes['deep_learning.results.four_image_steps'] = None
        changes['deep_learning.results.four_image_max_weight_diff'] = None
        changes['deep_learning.status.four_image_experiment'] = 'todo'
    script = args.workspace_root.resolve() / 'scripts/docs.py'
    subprocess.run([sys.executable, str(script), 'set-many', json.dumps(changes, ensure_ascii=False)], check=True)


if __name__ == '__main__':
    main()
