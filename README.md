<!-- 자동 생성: scripts/update_docs.py 및 scripts/readme_body.md에서 수정 -->
# 딥러닝 기말 프로젝트: 기울기 누적

8장씩 나누어 처리하면서 32장 배치의 가중치 갱신을 재현할 수 있는지 비교했다.

- A: 32장 평균 손실로 한 번 갱신
- B: 8장 평균 손실로 매번 갱신
- C: 8장 평균 손실을 4로 나누어 네 묶음 누적 후 한 번 갱신

## 실제 결과

| 방법 | 첫 32장 후 A 대비 최대 차이 | 총 갱신 | 정답 수 | 정확도 |
| --- | --- | --- | --- | --- |
| A | 0.000000000e+00 | 200 | 457/517 | 88.3946% |
| B | 1.152164489e-02 | 800 | 493/517 | 95.3578% |
| C | 7.450580597e-09 | 200 | 457/517 | 88.3946% |

4장 조건: 첫 32장만 실행, 갱신 1회, A 대비 차이 `7.450580597e-09`.

C는 A와 첫 갱신이 거의 같았다. B의 테스트 정확도는 더 높았지만 갱신 횟수도 네 배였으므로 A를 재현한 결과로 보지는 않았다. 모델 시드 42, 동일한 초기 상태와 샘플 순서를 사용했다.

## 환경 설치

실제 실행 환경은 Intel Mac, Python 3.9.6, CPU다. PyTorch 2.2.x가 Intel Mac을 지원하는 마지막 버전이어서 2.2.2를 사용했다([공식 안내](https://pytorch.org/blog/pytorch2-2/)). 최신 Python에서는 이 버전의 wheel이 없을 수 있으므로 Python 3.9 가상환경을 권장한다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

최소 직접 의존성은 requirements-deep-learning.txt에, 실제 설치된 전체 버전은 requirements-lock.txt에 기록했다. 이미 환경이 있다면 실행 전에 `source .venv/bin/activate`만 하면 된다.

## 실행 순서

```sh
# A/B/C: 같은 초기 상태에서 각각 5에포크
python -m deep_learning.run --experiment basic
# 기본 실험의 초기 상태와 첫 가중치를 사용해 4장 조건 비교
python -m deep_learning.run --experiment four-image
# 결과 JSON으로 문서 갱신
python scripts/update_docs.py
# 검증
python -m unittest discover -s tests -v
python scripts/update_docs.py --check
```

데이터는 scikit-learn에 포함되어 있어 실행 시 별도 데이터 다운로드가 필요 없다. `basic`을 다시 실행하면 기존 4장 결과는 초기화된다. 이어서 four-image와 문서 갱신을 실행한다. 다른 경로에 저장하려면 두 실험에 같은 `--output 경로`를 지정한다. 문서와 보고서 생성은 기본 결과 폴더를 사용한다.

## 결과 파일

`outputs/deep-learning/`에 다음 파일이 저장된다.

- results.json, results.csv: 첫 가중치 차이, step 횟수, 정답 수와 정확도
- initial_state.pt, first32_weights.pt: 공통 초기 상태와 비교 가중치
- split_indices.npz: 학습/테스트 원본 인덱스
- prediction.json: 실행 전 기본 실험과 4장 조건의 예상
- run_metadata.json: 실제 실행 시각, 패키지 버전, 시드, 원본 코드 커밋과 해시

학습은 CPU float32, 단일 스레드로 수행했다. 정확도는 JSON에 0~1 비율로, 문서에 백분율로 표시한다. 손실의 에포크 평균은 갱신 중 모델이 달라지는 B와 A/C의 동등성을 판정하는 기준으로 사용하지 않았다.

## 코드 위치

| 파일 | 역할 |
| --- | --- |
| deep_learning/data.py | 정규화 및 고정 분할 |
| deep_learning/model.py | 모델 및 초기 가중치 |
| deep_learning/engine.py | 손실 비중, backward, step, zero_grad |
| deep_learning/evaluate.py | 테스트 평가 |
| deep_learning/run.py | 기본 실험과 조건 변경 |
| deep_learning/export.py | 별도 작업 폴더의 중앙 문서 상태 반영 |
| tests/test_experiment.py | 누적 결과와 스냅샷 검증 |

## 보고서와 발표

- [1차 설계 초안](reports/revisions/01-design.md)
- [2차 결과 반영본](reports/revisions/02-results.md)
- [발표 대본과 시연 순서](reports/presentation.md)
- [최신 결과](docs/STATUS.md)

보고서는 측정 결과와 현재 커밋 링크로 생성한다. 기본 저장 위치 reports/final은 Git에서 제외하여 최종 커밋을 만든 다음 해당 커밋 링크를 보고서에 넣을 수 있다. 제출용 보고서는 GitHub 코드와 별도로 제출한다.

```sh
python -m pip install -r requirements-report.txt
python scripts/build_report.py
```

macOS에서는 기본 한글 폰트를 사용한다. 다른 환경에서는 `--font /경로/한글폰트.ttf`로 한글을 지원하는 TrueType 폰트를 지정한다. `--output-dir 경로`로 제출 폴더를 바꿀 수 있다.

원래 작업 폴더의 중앙 문서까지 갱신하려면 해당 폴더에 docs/STATE.md와 scripts/docs.py가 있을 때 다음 명령을 사용한다. 저장소 단독 실행에는 필요 없다.

```sh
python -m deep_learning.export --workspace-root /작업폴더
```

실험 결과 JSON을 직접 고치지 않고 실험을 재실행해 갱신한다. README와 최신 결과 문서는 update_docs.py로 함께 생성한다. 보고서 회차는 작성 당시 내용을 보존한다.
