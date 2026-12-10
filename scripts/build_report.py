#!/usr/bin/env python3
"""측정 결과와 현재 커밋으로 3쪽 보고서 및 Markdown 원본을 생성한다."""
import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[1]


def sections(results, meta):
    b, c, four = results['methods']['B'], results['methods']['C'], results['four_image']
    return [
        ('1. 실험 질문과 방법', [
            ('결론', f"8장씩 처리해도 32장 배치의 갱신을 재현할 수 있었다. 네 묶음의 평균 손실을 각각 4로 나누어 기울기를 누적한 C는 첫 32장 처리 후 A와의 최대 가중치 차이가 {c['max_weight_diff_vs_A']:.9e}였다. 반면 매 8장마다 갱신한 B의 차이는 {b['max_weight_diff_vs_A']:.9e}였다. 이 실험의 목표에는 C가 적합하다."),
            ('실험 전 예상', 'C가 A에 가장 가까울 것으로 예상했다. 32장 평균 손실은 같은 크기의 8장 묶음 네 개의 평균 손실을 합해 4로 나눈 값이다. 같은 가중치에서 이 손실들을 미분해 더하면 32장을 한 번에 처리한 기울기와 같아진다. B는 뒤 묶음을 처리하기 전에 가중치가 바뀌므로 같은 갱신이 아니다.'),
            ('공통 설정', 'scikit-learn의 load_digits를 사용했다. 8×8 이미지를 길이 64로 펼치고 픽셀 값을 16으로 나누었다. train_test_split에서 train_size=1280, stratify=y, random_state=42로 분할했으며 테스트는 517장이다. 모델은 Linear(64,32) → ReLU → Linear(32,10)이다. 출력 점수에 평균 교차 엔트로피를 적용했다. SGD의 학습률은 0.1, 모멘텀은 0이며 5에포크 학습했다.'),
            ('비교 조건 통제', '모델 시드는 42다. 초기 state_dict를 복사하고 A/B/C 모두 새 모델과 새 optimizer에서 시작했다. 분할 후 학습 순서를 고정하고 매 에포크 shuffle 없이 사용했다. A의 첫 32장과 B/C의 첫 네 묶음은 같은 샘플이다. CPU, float32, 단일 스레드에서 실행했다.'),
        ]),
        ('2. 측정 결과와 해석', [
            ('측정 방법', '첫 32장을 처리한 직후 첫 번째 선형 층의 가중치를 detach().clone()으로 저장했다. A는 한 번, B는 네 번, C는 한 번 갱신한 시점이다. 각 위치의 가중치 차이에서 최대 절댓값을 구했다. 총 갱신 횟수는 optimizer.step() 직후 카운터로 셌다. 최종 테스트는 eval 모드와 no_grad에서 같은 517장으로 수행했다.'),
            ('결과 해석', f"A와 C의 정답 수는 {c['correct']}/517로 같았다. B는 {b['correct']}/517로 이 실행에서는 더 높은 정확도를 보였다. 그러나 B의 갱신 횟수는 A의 네 배이고 첫 32장 가중치도 달랐다. 따라서 높은 정확도만으로 A의 학습을 재현했다고 판단할 수 없다. A-C의 작은 차이는 부동소수점 연산의 합산 순서 차이와 양립한다. 수학적으로 같은 기울기여도 비트 단위의 일치까지 보장하는 것은 아니다."),
            ('8장 제한에서의 선택', '32장 배치의 가중치 갱신을 재현하는 목적에는 C를 선택한다. 작은 묶음마다 계산 그래프를 사용한 뒤 기울기만 남기므로 한 번에 8장을 처리할 수 있다. B는 별도의 학습 방식이며, 정확도를 우선하는 다른 문제에서는 추가 비교 대상이 될 수 있다. 이 실험에서는 학습률이나 에포크를 바꾸어 B와 갱신 횟수를 맞추지 않았다.'),
        ]),
        ('3. 4장 조건과 재현 확인', [
            ('조건 변경 전 예상', '한 번에 4장만 처리한다면 32/4=8묶음을 모아야 한다. 각 묶음의 평균 손실을 8로 나누어 backward하고 마지막에 step을 한 번 실행할 것으로 예상했다. 실행 전에 이 예측을 prediction.json에 기록했다.'),
            ('직접 실행 결과', f"저장한 동일한 초기 가중치로 돌아가 학습 데이터의 첫 32장만 실행했다. 갱신은 {four['steps']}회였고 A 대비 최대 가중치 차이는 {four['max_weight_diff_vs_A']:.9e}였다. 갱신 횟수와 작은 가중치 차이는 예상과 맞았다. 예상과 달랐다면 가장 먼저 (loss * ((stop - pos) / (end - start))).backward() 줄을 확인하겠다. 4장 조건에서 손실 비중이 1/8이 아니면 누적 기울기의 크기가 달라지기 때문이다. 이어서 zero_grad와 step이 누적 묶음 바깥에 있는지 확인한다."),
            ('재현 및 검증', f"Python {meta['python']}, torch {meta['versions']['torch']}, scikit-learn {meta['versions']['scikit-learn']}, NumPy {meta['versions']['numpy']}를 사용했다. 데이터 분할·순서, 독립적인 32장 갱신 대비 누적 결과, 첫 가중치 스냅샷과 갱신 시점을 검사하는 unittest 3개를 통과했다. initial_state.pt, first32_weights.pt, split_indices.npz, results.json/CSV와 run_metadata.json을 저장했다. 아래 명령으로 기본 실험과 조건 변경을 재실행할 수 있다."),
            ('한계', '하나의 분할과 모델 시드로 수행한 작은 신경망 실험이다. 일반적인 정확도 우열을 주장하지 않는다. 메모리 사용량은 측정하지 않았으며 8장 제한은 과제의 가정이다. 배치 정규화, 드롭아웃, 추가 층은 사용하지 않았다. 서로 다른 하드웨어나 패키지 버전에서는 마지막 자릿수가 달라질 수 있다.'),
        ]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/final')
    parser.add_argument('--font', type=Path, default=Path(os.environ.get('REPORT_FONT', '/System/Library/Fonts/Supplemental/AppleGothic.ttf')))
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error('한글 TrueType 폰트를 --font 경로로 지정하세요.')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    r = json.loads((ROOT / 'outputs/deep-learning/results.json').read_text())
    meta = json.loads((ROOT / 'outputs/deep-learning/run_metadata.json').read_text())
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    url = 'https://github.com/sooyeon2/deeplearning/commit/' + commit
    date = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d')
    data = [['방법', '첫 32장 후 A와 최대 차이', '총 갱신', '정답 수', '정확도']]
    for name in ('A', 'B', 'C'):
        v = r['methods'][name]
        data.append([name, f"{v['max_weight_diff_vs_A']:.9e}", str(v['steps']), f"{v['correct']}/517", f"{v['accuracy']:.4%}"])
    pages = sections(r, meta)
    pdfmetrics.registerFont(TTFont('Korean', str(args.font)))
    body = ParagraphStyle('BodyKR', fontName='Korean', fontSize=10, leading=16, wordWrap='CJK', spaceAfter=9)
    heading = ParagraphStyle('HeadKR', parent=body, fontSize=15, leading=22, spaceAfter=15)
    sub = ParagraphStyle('SubKR', parent=body, fontSize=11, leading=17, textColor=colors.HexColor('#17415c'), spaceBefore=6, spaceAfter=4)
    small = ParagraphStyle('SmallKR', parent=body, fontSize=8, leading=12)
    story, md = [], ['# 숫자 이미지 8장씩으로 32장 배치 학습 재현하기', '', f'조수연 | 최종본 작성: {date}', '', 'GitHub 프로필: https://github.com/sooyeon2', '', f'최종 제출 커밋: {url}', '']
    def para(text, style=body):
        return Paragraph(escape(text), style)
    for i, (title, paragraphs) in enumerate(pages):
        if i:
            story.append(PageBreak())
        if i == 0:
            story += [para('숫자 이미지 8장씩으로 32장 배치 학습 재현하기', heading), para(f'조수연 | {date}', small), Paragraph('GitHub 프로필: <link href="https://github.com/sooyeon2" color="#17415c">https://github.com/sooyeon2</link>', small), Paragraph(f'최종 제출 커밋: <link href="{url}" color="#17415c">{commit}</link>', small), Spacer(1, 5*mm)]
        story.append(para(title, heading))
        md += ['## ' + title, '']
        for j, (label, text) in enumerate(paragraphs):
            story += [para(label, sub), para(text)]
            md += ['### ' + label, '', text, '']
            if i == 1 and j == 0:
                table = Table([[para(cell, small) for cell in row] for row in data], colWidths=[15*mm, 65*mm, 22*mm, 28*mm, 30*mm], repeatRows=1)
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf0f4')),('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#b9c9d3')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
                story += [table, Spacer(1, 4*mm)]
                md += ['| ' + ' | '.join(data[0]) + ' |', '| --- | --- | --- | --- | --- |'] + ['| ' + ' | '.join(row) + ' |' for row in data[1:]] + ['']
        if i == 2:
            for cmd in ['python -m deep_learning.run --experiment basic', 'python -m deep_learning.run --experiment four-image', 'python -m unittest discover -s tests -v']:
                story.append(para(cmd, small))
                md.append('`' + cmd + '`')
    def footer(canvas, doc):
        canvas.setFont('Korean', 8)
        canvas.setFillColor(colors.HexColor('#53616a'))
        canvas.drawString(22*mm, 15*mm, '딥러닝 기말 프로젝트 | 조수연')
        canvas.drawRightString(A4[0]-22*mm, 15*mm, str(doc.page))
    doc = SimpleDocTemplate(str(out / 'deep-learning-report.pdf'), pagesize=A4, rightMargin=24*mm, leftMargin=24*mm, topMargin=18*mm, bottomMargin=23*mm, title='기울기 누적으로 32장 배치 학습 재현하기', author='조수연')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    (out / 'deep-learning-report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('보고서 생성:', out)
    print('최종 제출 커밋:', commit)


if __name__ == '__main__':
    main()
