import cv2
import numpy as np
import json

from pathlib import Path

from src.stitching import (
    estimate_pairwise_homographies,
    chain_homographies,
    stitch_panorama
)


# 1. Homography Chaining 검증
H01 = np.array([
    [1, 0, -10],
    [0, 1, 0],
    [0, 0, 1]
], dtype=float)

H12 = np.array([
    [1, 0, -15],
    [0, 1, 0],
    [0, 0, 1]
], dtype=float)

G = chain_homographies(
    [H01, H12], ref_index=1
)

assert np.allclose(G[0], H01)
assert np.allclose(G[1], np.eye(3))
assert np.allclose(
    G[2], np.linalg.inv(H12)
)

print("1. Middle Reference Chaining: PASS")


# 2. First Reference 검증
G = chain_homographies(
    [H01, H12], ref_index=0
)

assert np.allclose(G[0], np.eye(3))

assert np.allclose(
    G[1], np.linalg.inv(H01)
)

assert np.allclose(
    G[2],
    np.linalg.inv(H01)
    @ np.linalg.inv(H12)
)

print("2. First Reference Chaining: PASS")


# 3. Set 1 프레임 전체 불러오기
paths = sorted(
    Path("set1_frames").glob("frame_*.jpg")
)

images = []

for path in paths:

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(str(path))

    images.append(image)

assert len(images) >= 3

print("3. Frame Loading: PASS")
print("Total frames:", len(images))


# 4. 인접 프레임 Homography 계산
pair_h, stats = estimate_pairwise_homographies(
    images
)

assert len(pair_h) == len(images)-1

print("4. Pairwise Homography: PASS")

for s in stats:

    print("Pair:", s["pair"])
    print("Matches:", s["matches"])
    print("Inliers:", s["inliers"])
    print("Inlier Ratio:", s["inlier_ratio"])
    print("Mean Error:", s["mean_error"])


# 5. 최종 Panorama 생성
panorama, mask, transforms = stitch_panorama(
    images, pair_h,
    reference='middle',
    width=50
)

assert mask.any()

print("5. Panorama Stitching: PASS")
print("Panorama size:", panorama.shape)


# 6. 결과 이미지 저장
assert cv2.imwrite(
    "panorama_set1_middle.jpg",
    panorama
)

print("6. Visualization: PASS")


# 7. 통계 및 Homography 저장
result = {
    "reference": "middle",
    "reference_index": len(images)//2,
    "blending_width": 50,
    "frames": [str(p) for p in paths],
    "canvas_height": int(panorama.shape[0]),
    "canvas_width": int(panorama.shape[1]),
    "valid_pixels": int(mask.sum()),
    "pairs": stats,
    "pair_homographies": [
        H.tolist() for H in pair_h
    ],
    "transforms": [
        H.tolist() for H in transforms
    ]
}

with open(
    "stitching_stats.json",
    "w", encoding="utf-8"
) as f:

    json.dump(
        result, f, indent=4
    )

print("7. Statistics Saving: PASS")

print("결과 이미지: panorama_set1_middle.jpg")
print("통계 파일: stitching_stats.json")