# SSD300 · Revisiting small-object detection on PASCAL VOC

How much can one anchor change improve small-object matching? On VOC 2012 validation annotations, changing one square per location increased prior coverage at IoU 0.50 from **53.32% to 68.75%**. At IoU 0.75, coverage fell. Measuring detection AP requires a separate training run.

[실험 기록과 재현 명령](CPU_EXPERIMENT.md) · [클래스별 결과](results/coverage.csv) · [쌍체 비교](results/paired.csv) · [2023년 팀 발표자료](DL_final%28최종%29.pdf)

## 2023년에 남긴 질문

2023년 3월부터 6월까지 팀 프로젝트에서 VGG16 기반 SSD300으로 VOC 2012 객체를 검출했습니다. 제공된 SSD 구현을 바탕으로 학습 코드를 수정하고 최적화 방법과 학습 기간에 따른 성능을 비교했습니다. 작은 물체를 자주 놓쳐 기본 박스의 크기와 비율도 바꾸려 했지만, 예측 헤드가 출력하는 박스 수와 맞지 않아 당시에는 변경을 되돌렸습니다.

2026년에 이 문제를 다시 살펴보면서 먼저 한 가지를 확인했습니다. **학습을 시작하기 전부터 작은 물체와 겹치는 기본 박스가 부족했을까?** 각 정답 상자와 가장 많이 겹치는 기본 박스를 찾고, 그 IoU가 기준 이상인 정답의 비율을 측정했습니다.

## 어떤 박스를 바꿨나

![학습 세트의 크기별 탐색과 검증 세트의 객체 크기별 매칭률](results/priors.png)

| 실험 | 작은 물체 | 중간 물체 | 큰 물체 | 전체 |
| --- | ---: | ---: | ---: | ---: |
| 기존 SSD300 | 53.32% | 95.17% | 99.85% | 92.26% |
| 첫 특징맵의 기준 크기를 30 → 24 px로 변경 | 68.36% | 91.16% | 99.85% | 92.80% |
| **첫 정사각형만 30 → 18 px로 변경** | **68.75%** | **95.17%** | **99.85%** | **94.24%** |

VOC 2012 val 5,823장, difficult 제외 13,841개 정답, IoU ≥ 0.50 기준입니다. 300 × 300 입력에서 면적이 32² 픽셀 미만이면 작은 물체로 분류했습니다.

첫 실험에서는 직사각형과 두 번째 정사각형도 함께 작아져 중간 물체의 매칭률이 떨어졌습니다. 그래서 두 번째 실험에서는 38 × 38 특징맵의 각 위치에서 가장 작은 정사각형만 바꿨습니다. 전체 박스 8,732개 가운데 1,444개의 폭과 높이만 달라집니다. 중심 위치와 예측 헤드 크기는 그대로입니다.

작은 물체 1,776개 중 기준을 넘은 정답은 947개에서 1,221개로 늘었습니다. 새로 매칭된 291개와 매칭을 잃은 17개를 함께 집계했습니다. 단, **IoU 0.75에서는 10.08%에서 6.87%로 하락**했습니다. 같은 검증 세트를 두 설계에 사용한 탐색 실험입니다. 실제 검출 성능은 같은 초기 가중치로 재학습한 뒤 AP와 작은 물체 재현율로 비교해야 합니다.

## 코드에서 달라진 부분

| 기존 제약 | 변경 내용 |
| --- | --- |
| 기본 박스를 조정할 때 모델 설정을 직접 수정해야 했습니다. | [공통 설정](utils/config.py)으로 학습과 평가에 같은 옵션을 적용하고 원래 설정을 기본값으로 유지했습니다. |
| 손실 로그만으로는 어느 클래스에서 놓쳤는지 알기 어려웠습니다. | [평가기](voc_eval.py)가 클래스별 AP50, 재현율, 작은 물체 재현율을 따로 출력합니다. |
| 정답이 없는 이미지와 중복 검출을 확인할 방법이 부족했습니다. | [회귀 테스트](test_voc.py)에서 빈 정답, difficult, 중복 검출, 변경된 박스 수와 손실 계산을 검사합니다. |

## 실행

Python 3.12에서 검증했습니다. 아래 두 검사는 VOC 이미지나 사전학습 가중치 없이 실행할 수 있습니다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python smoke_voc.py
```

VOC 2012의 `Annotations`와 `ImageSets/Main`이 있으면 아래 명령으로 정답 상자의 매칭률을 계산할 수 있습니다. 출력은 새 폴더에 저장합니다.

```sh
python voc_eval.py --voc data/VOC2012 --split val --square-only --scales 18 30 --out runs/val_comparison
```

[전체 실험 절차](CPU_EXPERIMENT.md)에는 두 설계의 학습 세트 탐색, 검증 세트 비교, 그림 생성과 [SSD 학습](SSD_training.py) 명령이 있습니다. `--weights`로 시작하면 모델 가중치만 복원되며 옵티마이저와 난수 상태는 새로 시작합니다.
