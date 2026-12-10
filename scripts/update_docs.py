#!/usr/bin/env python3
"""실험 JSON에서 README와 최신 결과 문서를 생성한다. --check로 비교만 수행."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render():
    r = json.loads((ROOT / 'outputs/deep-learning/results.json').read_text())
    rows = ['| 방법 | 첫 32장 후 A 대비 최대 차이 | 총 갱신 | 정답 수 | 정확도 |', '| --- | --- | --- | --- | --- |']
    for name, v in r['methods'].items():
        rows.append(f"| {name} | {v['max_weight_diff_vs_A']:.9e} | {v['steps']} | {v['correct']}/{v['total']} | {v['accuracy']:.4%} |")
    table = '\n'.join(rows)
    four = r.get('four_image')
    condition = (f"4장 조건: 첫 32장만 실행, 갱신 {four['steps']}회, A 대비 차이 `{four['max_weight_diff_vs_A']:.9e}`." if four else '4장 조건: 아직 실행하지 않음.')
    intro = '''<!-- 자동 생성: scripts/update_docs.py 및 scripts/readme_body.md에서 수정 -->
# 딥러닝 기말 프로젝트: 기울기 누적

8장씩 나누어 처리하면서 32장 배치의 가중치 갱신을 재현할 수 있는지 비교했다.

- A: 32장 평균 손실로 한 번 갱신
- B: 8장 평균 손실로 매번 갱신
- C: 8장 평균 손실을 4로 나누어 네 묶음 누적 후 한 번 갱신

## 실제 결과

'''
    body = (ROOT / 'scripts/readme_body.md').read_text(encoding='utf-8')
    return {'README.md': intro + table + '\n\n' + condition + '\n\n' + body,
            'docs/STATUS.md': '<!-- 자동 생성: outputs/deep-learning/results.json 기준 -->\n# 최신 실험 결과\n\n' + table + '\n\n' + condition + '\n\n기본 실험과 4장 실험은 완료했다. 발표 대본은 준비했으며 실제 발표 녹화는 별도 진행해야 한다.\n\n보고서 초안 이력은 reports/revisions에 보관하며 과거 초안을 최신 결과로 덮어쓰지 않는다.\n'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    stale = []
    for name, text in render().items():
        path = ROOT / name
        if args.check:
            if not path.exists() or path.read_text(encoding='utf-8') != text:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
    if stale:
        raise SystemExit('문서 동기화 필요: ' + ', '.join(stale))
    print('문서 최신 상태 확인 완료.' if args.check else '실험 문서 업데이트 완료.')


if __name__ == '__main__':
    main()
