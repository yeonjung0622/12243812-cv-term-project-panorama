# Computer Vision Term Project — Panorama Stitching

2026학년도 2학기 컴퓨터 비전 기말 프로젝트  
디자인테크놀로지학과 12243812 우연정

## 1. 프로젝트 개요

스마트폰 영상에서 프레임을 추출하고 특징점 검출, 특징점 매칭, Homography 추정, RANSAC, Warping, Alpha Blending을 거쳐 파노라마를 생성한다. 각 단계의 알고리즘과 파라미터에 따른 성능 차이를 E1a~E9 실험으로 비교한다.

주요 알고리즘은 NumPy로 직접 구현했으며, OpenCV는 영상·이미지 입출력, 색상 변환, 시각화 및 제공된 테스트 도구 등에 사용하였다.

## 2. 실행 환경

- 운영체제: Windows
- Python: 3.12
- NumPy: 2.4.1
- OpenCV 모듈 버전: 5.1.0
- opencv-python 패키지 버전: 5.1.0.95

프로젝트 최상위 폴더에서 다음 명령어를 실행한다.

```powershell
py -m pip install -r requirements.txt
```

저장소의 `requirements.txt`에는 `numpy==2.4.1`, `opencv-python==5.1.0`이 기재되어 있다. 위 OpenCV 버전은 실제 실행 시 확인한 모듈 버전이다. 배포 패키지 버전 표기가 다를 수 있으므로 설치 오류가 발생하면 원래 실행 환경에서 `py -m pip show numpy opencv-python`을 확인한다.

## 3. 촬영 데이터

| 항목 | Set 1 | Set 2 (12월 14일 재촬영) |
| --- | --- | --- |
| 촬영 방식 | 제자리 회전 | 동일 장소에서 측면 이동 |
| 스마트폰 | Samsung Galaxy S26 | Samsung Galaxy S26 |
| 렌즈 | 1× | 1× |
| 촬영 방향 | 가로 | 가로 |
| 손떨림 보정 | ON | ON |
| 노출 및 초점 | 고정 | 고정 |
| 영상 해상도 / FPS | 1920×1080 / 30 | 1920×1080 / 30 |
| 전체 프레임 수 | 339 | 406 |
| 영상 길이 | 11.30초 | 13.53초 |
| 추정 회전각 | 63.4° | 해당 없음 |
| 추정 회전 속도 (중앙값 / 최대) | 5.81°/s / 7.79°/s | 해당 없음 |
| 측면 이동 거리 | 해당 없음 | 약 3m |
| 가까운 물체까지의 거리 | 해당 없음 | 나무까지 약 1m |
| 선명한 프레임 수 | 339/339 | 406/406 |
| 선택된 원본 프레임 번호 | 4, 162, 294 | 6, 400 |
| 추출 프레임 수 / 해상도 | 3장 / 1280×720 | 2장 / 1280×720 |
| 프레임 추출 검사 경고 | 없음 | 없음 |

촬영 설정과 실제 이동·물체 거리는 촬영자 확인에 따른 값이다. 회전각과 회전 속도는 제공된 추출 도구가 수평 시야각 70°를 가정하여 추정한 값이다. Set 2는 2026년 12월 14일 가까운 물체의 시차를 확인하기 위해 재촬영하였다. Set 1과 E1a~E8은 기존 데이터를 유지하고 E9 및 관련 보충 검증만 갱신하였다. 촬영 날짜와 조명 차이는 실험 결과에 영향을 줄 수 있다.

### 원본 영상

- [Set 1 원본 영상](set1.mp4)
- [Set 2 원본 영상 (재촬영본)](set2.mp4)

두 영상은 프로젝트 최상위 폴더에 포함되어 있다. 기존 추출 프레임을 사용하면 대부분의 실험을 원본 영상 재처리 없이 실행할 수 있다.

### 프레임 추출

기존 추출 결과는 `set1_frames/`, `set2_frames/`에 저장되어 있으며, 프레임 번호 및 촬영 분석 결과는 각 폴더의 `summary.json`에서 확인할 수 있다.

```powershell
py extract_frames.py set1.mp4 --set 1 --overlap 0.6 --long-side 1280 -o set1_frames
py extract_frames.py set2.mp4 --set 2 --overlap 0.6 --long-side 1280 -o set2_frames
```

위 명령어는 기존 추출 프레임을 덮어쓸 수 있으므로 기존 실험을 재현할 때는 저장된 프레임을 우선 사용한다.

## 4. 주요 파일 구조

```text
cv_project/
├── set1.mp4
├── set2.mp4
├── src/
│   ├── img_processing.py
│   ├── harris.py
│   ├── SIFT.py
│   ├── matching.py
│   ├── homography.py
│   ├── ransac.py
│   ├── warping.py
│   ├── blending.py
│   └── stitching.py
├── set1_frames/
├── set2_frames/
├── results/
├── extract_frames.py
├── test_pairs.py
├── test_stitching.py
├── select_checkpoints.py
├── checkpoints.json
├── stitching_stats.json
├── panorama_set1_middle.jpg
├── experiments.py
├── verify_review.py
├── requirements.txt
└── README.md
```

| 파일 | 역할 |
| --- | --- |
| `img_processing.py` | Gaussian Filtering, Gradient, Bilinear Interpolation |
| `harris.py` | Harris Corner Detector |
| `SIFT.py` | Gaussian Pyramid, DoG, Orientation, 128차원 Descriptor |
| `matching.py` | 특징점 매칭 및 Ratio Test |
| `homography.py` | DLT, 좌표 정규화 및 Reprojection Error |
| `ransac.py` | Inlier 판별, Homography 추정 및 Refitting |
| `warping.py` | Canvas 계산, Forward/Inverse × Nearest/Bilinear Warping |
| `blending.py` | Linear Alpha Blending |
| `stitching.py` | Homography 연결 및 파노라마 생성 |

## 5. 실험 실행 방법

각 실험은 프로젝트 최상위 폴더에서 독립적으로 실행한다. 결과 이미지와 통계 파일은 `results/` 아래 해당 실험 폴더에 저장된다.

| 실험 | 비교 내용 | 실행 명령어 |
| --- | --- | --- |
| E1a | Harris와 SIFT 검출기 비교 | `py experiments.py --e1a` |
| E1b | SIFT 개선 및 Ablation Study | `py experiments.py --e1b` |
| E2 | Ratio Test 기준값 비교 | `py experiments.py --e2` |
| E3 | Homography 정규화 및 Refitting 비교 | `py experiments.py --e3` |
| E4 | RANSAC 반복 횟수와 Threshold 비교 | `py experiments.py --e4` |
| E5 | Forward/Inverse × Nearest/Bilinear 4가지 비교 | `py experiments.py --e5` |
| E6 | Alpha Blending 폭 비교 | `py experiments.py --e6` |
| E7 | 프레임 추출 간격 비교 | `py experiments.py --e7` |
| E8 | First / Middle Reference 비교 | `py experiments.py --e8` |
| E9 | 측면 이동에 따른 Parallax 분석 | `py experiments.py --e9` |

E1b의 Baseline만 별도로 실행하려면 다음 명령어를 사용한다.

```powershell
py experiments.py --e1b-baseline
```

E4의 기존 실행 기록을 유지하며 inlier 개수 분산만 추가하려면 `py experiments.py --e4-summary`를 실행한다.

### 실험 재현 시 유의사항

- E3·E4는 `checkpoints.json`의 수동 선택 좌표를 사용한다. 기존 결과 재현 시 좌표를 변경하지 않는다. 좌표를 새로 선택하려면 백업 후 `py select_checkpoints.py`를 실행한다.
- E7은 `results/E7/frames/`에 저장된 Set 1의 0~300번 구간 프레임과 `results/E7/checkpoints.json`을 사용한다. 캐시 프레임이 없으면 `set1.mp4`가 필요하다.
- E8은 Canvas를 800만 픽셀로 제한한다. First Reference가 제한을 초과하면 원래 크기의 파노라마 대신 25% 축소 미리보기(`results/E8/panorama_first_preview.png`)를 자동으로 생성한다. 면적 통계는 원래 크기를 기준으로 계산한다.
- E4의 개별 실행 통계는 `raw_stats.csv/json`, E7의 프레임 쌍별 통계는 `pair_stats.csv/json`, E9의 파노라마 통계는 `panorama_stats.csv/json`에 저장된다.
- 라이브러리 버전 차이에 따라 일부 특징점 및 매칭 수, 실행 시간이 달라질 수 있다.

## 6. 파노라마 기본 설정

| 항목 | 설정 |
| --- | --- |
| 특징점 및 Descriptor | Baseline SIFT |
| Ratio Test | 0.75 |
| RANSAC 반복 횟수 | 500 |
| Inlier Threshold | 3px |
| Random Seed | 0 |
| 좌표 정규화 | 사용 |
| Inlier 전체 Refitting | 사용 |
| Reference Frame | Middle |
| Warping | Inverse Bilinear |
| Blending 폭 | 50px |

![Set 1 파노라마](results/E8/panorama_middle.png)

E1b에서는 Scale-dependent Window(A), Gaussian Weighting(B), Descriptor Clipping(C)을 비교한다. 합성 변환 실험에서는 A+C 조합이 가장 좋은 결과(정답 대응점 2,929개, 평균 Precision 85.88%)를 보였으나 실제 인접 프레임에서 별도로 최적성을 확인하지 않았으므로 E2~E9 및 최종 파노라마에서는 변수 통제를 위해 Baseline SIFT를 사용하였다.

기본 파노라마 생성 과정은 다음 명령어로 확인할 수 있다.

```powershell
py test_stitching.py
```

## 7. 추가 검증

2026년 12월 13일 검토 의견을 바탕으로 회전 이미지의 좌표 변환, E3 체크포인트 위치, E6의 200px 및 전체 폭 혼합 결과, E9의 RANSAC 반복 횟수를 추가 확인하였다.

기존 E6 결과 및 `stitching_stats.json`이 있는 상태에서 다음 명령어를 실행한다.

```powershell
py verify_review.py
```

추가 검증 결과는 `results/review_checks/verification.json` 및 관련 이미지에 저장된다. 12월 14일 새 Set 2 데이터로 검증을 갱신하였다. E1b의 회전 재검증에서 15°, 30°, 90°의 정답 대응점 수는 각각 383, 866, 1,027개로 원본 통계와 일치하였다. E9의 500회와 6,000회 비교는 Seed 0에서 수행하였다. 기존 E1a~E8 실험 CSV는 유지하였다.

### E9 최종 결과 (재촬영본)

| 데이터 / 조건 | Matches | Inliers | Outliers | Inlier Ratio | 평균 Inlier 오차 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Set 1 (0–1), 500회 | 202 | 167 | 35 | 82.67% | 0.791px |
| Set 1 (1–2), 500회 | 159 | 123 | 36 | 77.36% | 1.095px |
| Set 2 (0–1), 500회 | 184 | 81 | 103 | 44.02% | 0.796px |
| Set 2 (0–1), 6,000회 (보충 검증) | 184 | 85 | 99 | 46.20% | 1.002px |

![Set 2 파노라마 (500회)](results/E9/panorama_set2.png)

Set 2의 기본 파노라마는 1614×848px이며, 6,000회 보충 검증에서는 1680×876px이다. 반복 횟수를 12배 늘렸으나 inlier 비율은 약 2.17%p 증가하는 데 그쳤다. 카메라의 측면 이동에 따른 깊이별 위치 변화와 단일 Homography의 한계를 시사한다. 단, 하나의 Seed에서 비교한 결과이므로 다른 요인의 영향을 완전히 배제할 수 없으며, 파노라마 생성 성공이 전체 장면의 정확한 정렬을 보장하는 것은 아니다.

- [기본 E9 통계](results/E9/stats.csv)
- [파노라마 통계](results/E9/panorama_stats.csv)
- [추가 검증 통계](results/review_checks/verification.json)

## 8. 평가 방법 및 한계

- E1a의 합성 축소 영상은 제공된 `test_pairs.py`의 알려진 변환으로 평가한다. 실제 인접 프레임은 추정 Homography를 기준으로 평가하므로 독립적인 Ground Truth는 아니다.
- E3·E4·E7은 수동 선택한 체크포인트를 이용한다. 체크포인트의 분포 및 좌표 선택 정확도에 따라 오차가 달라질 수 있다.
- E4는 10회 실행별 평균 재투영 오차 및 inlier 개수의 모분산(`ddof=0`)을 기록한다.
- E5의 구멍 비율은 Inverse Bilinear의 유효 영역을 기준으로 측정한다. Forward Bilinear는 네 주변 픽셀에 가중치를 분배한다. 본인 PC에서 확인한 hole 비율은 Forward Nearest 37.88%/41.83%, Forward Bilinear 0.69%/2.05%, Inverse 두 방식 0%였다.
- E6의 Seam Jump는 중앙 경계의 인접 픽셀 차이를 측정하며 전체 Ghosting을 직접 평가하지 않는다.
- 단일 Homography는 이상적인 순수 회전 또는 평면 장면에서 성립한다. Set 2는 측면 이동과 여러 깊이의 물체를 포함하므로 이 가정이 깨진다. 낮은 inlier 비율의 모든 원인을 시차로 단정할 수는 없다.

## 9. 참고문헌 및 AI 사용

1. D. G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91–110, 2004. [논문 원문](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
2. Computer Vision Lecture 6 — Feature Descriptors, 2026-2학기 강의자료.
3. Computer Vision Lecture 7 — Panorama, 2026-2학기 강의자료.
4. Computer Vision Term Project 과제 안내문 및 제공 코드(`extract_frames.py`, `test_pairs.py`).

ChatGPT와 Claude를 코드 구현 보조, 디버깅, 결과 검토 및 보고서 작성 보조에 사용하였다. 상세 사용 내역과 수정 과정은 제출 보고서의 AI 사용 기록 및 Failure & Change Log에 기재하였다. 촬영, 수동 체크포인트 선택 및 본인 PC에서의 실행 결과 확인은 본인이 수행하였다.
