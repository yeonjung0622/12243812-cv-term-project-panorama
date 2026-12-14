import cv2
import numpy as np

from src.SIFT import sift_features
from src.matching import match_descriptors

from src.homography import (
    normalize_points,
    compute_homography,
    project_points,
    reprojection_errors
)

np.set_printoptions(
    precision=8,
    suppress=True
)

from src.ransac import ransac_homography


# 1. 테스트용 좌표
src = np.array([
    [0, 0],
    [100, 0],
    [100, 100],
    [0, 100],
    [30, 20],
    [70, 60],
    [20, 80],
    [80, 30]
], dtype=float)

dst = src + np.array([40, 20])


# 2. Coordinate Normalization
normalized, T = normalize_points(src)

assert np.allclose(
    normalized.mean(axis=0), 0
)

assert np.isclose(
    np.linalg.norm(
        normalized, axis=1
    ).mean(),
    np.sqrt(2)
)

print("1. Coordinate Normalization: PASS")


# 3. DLT Homography
H = compute_homography(src[:4], dst[:4])

predicted = project_points(src, H)

assert np.allclose(predicted, dst)

print("2. Homography DLT: PASS")
print(H)

# 정규화 미적용 검증
H = compute_homography(
    src, dst, normalize=False
)

assert np.allclose(
    project_points(src, H), dst
)

print("3. Unnormalized DLT: PASS")


# 4. Reprojection Error
errors = reprojection_errors(src, dst, H)

assert np.allclose(errors, 0)

print("4. Reprojection Error: PASS")


# 5. RANSAC Outlier 제거
bad_dst = dst.copy()

bad_dst[-2:] += np.array([120, -90])

H, mask = ransac_homography(
    src, bad_dst,
    iterations=100,
    threshold=1,
    seed=0
)

assert mask.sum() == 6
assert mask[:6].all()
assert not mask[6:].any()

print("5. RANSAC: PASS")


# 6. 실제 이미지 불러오기
img1 = cv2.imread("set1_frames/frame_000.jpg")
img2 = cv2.imread("set1_frames/frame_001.jpg")

if img1 is None or img2 is None:
    raise FileNotFoundError("이미지 경로 확인")

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)


# 7. SIFT + Matching
xy1, desc1 = sift_features(gray1)
xy2, desc2 = sift_features(gray2)

matches = match_descriptors(
    desc1, desc2, ratio=0.75
)

pts1 = xy1[matches[:, 0]]
pts2 = xy2[matches[:, 1]]


# 8. 실제 이미지 RANSAC
H, mask = ransac_homography(
    pts1, pts2,
    iterations=500,
    threshold=3.0
)

errors = reprojection_errors(
    pts1, pts2, H
)

assert H.shape == (3, 3)
assert np.isfinite(H).all()
assert len(mask) == len(matches)
assert mask.sum() >= 4

print("6. Image RANSAC: PASS")

print("Total Matches:", len(matches))
print("Inliers:", mask.sum())
print("Outliers:", (~mask).sum())
print("Inlier Ratio:", mask.mean())

print(
    "Mean Inlier Error:",
    errors[mask].mean()
)

print("Homography Matrix:")
print(H)


# 9. Inlier / Outlier 시각화
result = np.hstack((img1, img2))

width = img1.shape[1]

for i, j in matches[~mask]:

    x1, y1 = xy1[i]
    x2, y2 = xy2[j]

    p1 = (int(x1), int(y1))
    p2 = (int(x2)+width, int(y2))

    cv2.line(
        result, p1, p2, (0, 0, 255), 1
    )

for i, j in matches[mask]:

    x1, y1 = xy1[i]
    x2, y2 = xy2[j]

    p1 = (int(x1), int(y1))
    p2 = (int(x2)+width, int(y2))

    cv2.line(
        result, p1, p2, (0, 255, 0), 1
    )

assert cv2.imwrite(
    "ransac_result.jpg", result
)

print("7. Visualization: PASS")
print("결과 이미지: ransac_result.jpg")