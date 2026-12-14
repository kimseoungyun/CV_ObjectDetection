# SSD300 | 작은 물체와 기본 박스의 매칭

2023년 팀 프로젝트의 후속 분석이다. 2026년 12월 14일에 VOC 2012의 실제 train·val XML을 사용했다. 과거 체크포인트를 확보하지 못했으므로 이번 수치는 검출 AP와 분리해 읽는다.

![기본 박스 크기별 매칭과 검증 결과](results/priors.png)

## 질문과 결과

기본 박스 수와 예측 헤드 크기를 바꾸지 않고 작은 정답 상자에 더 가까운 박스를 배치할 수 있을까? 300×300 입력에서 원래 기본 박스 8,732개를 유지했다. 변경안은 첫 특징맵 38×38의 각 위치에서 작은 정사각형 한 개만 30에서 18로 줄인다. 총 1,444개의 중심은 고정하고 폭과 높이만 바꾼다.

| 검증 지표 | 기본 30 | 첫 스케일 24 | 정사각형만 18 |
| --- | ---: | ---: | ---: |
| 작은 객체, IoU ≥ .50 | 53.32% | 68.36% | 68.75% |
| 중간 객체, IoU ≥ .50 | 95.17% | 91.16% | 95.17% |
| 큰 객체, IoU ≥ .50 | 99.85% | 99.85% | 99.85% |
| 전체, IoU ≥ .50 | 92.26% | 92.80% | 94.24% |
| 작은 객체, IoU ≥ .75 | 10.08% | 5.91% | 6.87% |

작은 객체 1,776개 중 .50 기준을 새로 충족한 정답은 291개, 충족하지 못하게 된 정답은 17개다. 순증은 274개로 947개에서 1,221개가 됐다. 이미지 단위 쌍체 부트스트랩 2,000회에서 15.43%p 차이의 95% 구간은 13.26~17.59%p였다. .75에서는 오히려 3.21%p 하락했다. 표본 변동만 반영한 탐색적 구간이며 설계 선택의 불확실성은 포함하지 않는다.

## 측정 계약

- [VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/)의 trainval 아카이브에서 [미러](https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar)를 통해 XML과 Main 분할 목록만 로컬에 보관했다. 저장소에는 집계만 포함한다.
- train 5,717장, 일반 객체 13,609개. val 5,823장, 일반 객체 13,841개. difficult 제외. 300 기준 정규화 면적이 32²보다 작으면 small, 96² 미만까지 medium으로 정했다. 이 구간은 본 실험 정의다.
- 기존 학습 코드와 동일하게 XML의 네 좌표에서 각각 1을 빼고 가로·세로 크기로 나눈다. 회귀 전 priors와 각 정답의 최대 연속 좌표 IoU를 측정한다. 경계 밖 부분을 임의로 잘라내지 않는다. 학습 중 강제 매칭이나 클래스 예측은 포함하지 않는다.
- train에서 12, 15, 18, 21, 24, 27, 30을 비교했다. 첫 스케일 전체 변경 시 small @.50이 가장 높은 24를 val에서 비교했다. medium 손실 관찰 후 정사각형만 바꾸는 후속 가설을 만들고 train에서 18을 선택했다. 같은 val을 다시 사용했으므로 독립 최종 테스트로 해석하지 않는다.
- [전체 그룹별 지표](results/coverage.csv) · [쌍체 비교](results/paired.csv). 다음 실험은 학습률·초기 VGG·시드·학습 횟수가 같은 두 모델의 AP와 작은 물체 재현율 비교다. 18은 실험 옵션이며 기본 설정은 30으로 보존했다.

## CPU 재현

저장소 루트에서 실행한다. META는 VOC2012 디렉터리 또는 그 바로 아래 Annotations와 ImageSets/Main 경로를 담은 zip이다. 각 실행은 새 폴더를 사용한다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python smoke_voc.py
python voc_eval.py --voc data/voc-meta.zip --split train --scales 12 15 18 21 24 27 30 --out runs/train
python voc_eval.py --voc data/voc-meta.zip --split val --scales 24 30 --out runs/val
python voc_eval.py --voc data/voc-meta.zip --split train --square-only --scales 12 15 18 21 24 27 30 --out runs/square_train
python voc_eval.py --voc data/voc-meta.zip --split val --square-only --scales 18 30 --out runs/square_val
python compare_priors.py --out runs/summary
```

smoke_voc.py는 임시 합성 이미지와 임의 초기 가중치로 SSD 순전파, 손실, 역전파, 저장 및 재로딩과 평가까지 확인한다. 실제 평가에는 JPEG와 적합한 가중치가 필요하다.

```sh
python SSD_training.py --cpu --voc data/VOC2012 --vgg weights/vgg16_reducedfc.pth --batch-size 2 --epochs 1 --first-scale 18 --square-only --output runs/trial18
python voc_eval.py --voc data/VOC2012 --weights runs/trial18/ssd300_1.pth --first-scale 18 --square-only --out runs/eval18
```

기본 모델은 두 명령에서 --first-scale 18 --square-only를 모두 생략한다. 기존 체크포인트는 학습에 쓴 priors와 일치해야 한다. 같은 폴더에 config.json이 있으면 불일치를 검사한다. 외부 예측은 --predictions 파일로 읽으며 JSON 배열의 각 행은 [image_id, class_name, score, xmin, ymin, xmax, ymax]이고 좌표는 0~1이다. AP는 클래스별 점수 내림차순, IoU ≥ .50 일대일 매칭, difficult 무시, 중복 FP, 모든 재현율 지점에서 보간한다. 정답이 없는 클래스는 평균에서 제외한다. 이 로컬 집계는 과거 평가 조건이나 공식 서버와 동일하다고 가정하지 않는다.
