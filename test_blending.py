import cv2
import numpy as np

from src.SIFT import sift_features
from src.matching import match_descriptors
from src.ransac import ransac_homography

from src.warping import (
    compute_canvas,
    inverse_warping
)

from src.blending import alpha_blend


# 1. 간단한 Alpha Blending 검증
img1 = np.full(
    (3, 9, 3), 100, dtype=np.uint8
)

img2 = np.full(
    (3, 9, 3), 200, dtype=np.uint8
)

mask1 = np.zeros((3, 9), dtype=bool)
mask2 = np.zeros((3, 9), dtype=bool)

mask1[:, :7] = True
mask2[:, 2:] = True

result, mask = alpha_blend(
    img1, img2, mask1, mask2,
    width=4
)

assert np.all(result[:, 0] == 100)
assert np.all(result[:, 4] == 150)
assert np.all(result[:, 8] == 200)
assert mask.all()

print("1. Alpha Blending: PASS")


# 2. 실제 이미지 불러오기
img1 = cv2.imread(
    "set1_frames/frame_000.jpg"
)

img2 = cv2.imread(
    "set1_frames/frame_001.jpg"
)

if img1 is None or img2 is None:
    raise FileNotFoundError("이미지 경로 확인")


gray1 = cv2.cvtColor(
    img1, cv2.COLOR_BGR2GRAY
)

gray2 = cv2.cvtColor(
    img2, cv2.COLOR_BGR2GRAY
)


# 3. SIFT + Matching
xy1, desc1 = sift_features(gray1)
xy2, desc2 = sift_features(gray2)

matches = match_descriptors(
    desc1, desc2
)

pts1 = xy1[matches[:, 0]]
pts2 = xy2[matches[:, 1]]


# 4. RANSAC
H, mask = ransac_homography(
    pts1, pts2
)


# 5. Canvas 계산
T, out_shape = compute_canvas(
    [img1, img2],
    [H, np.eye(3)]
)


# 6. Inverse Warping
warped1, mask1 = inverse_warping(
    img1, T @ H, out_shape
)

warped2, mask2 = inverse_warping(
    img2, T, out_shape
)

overlap = mask1 & mask2

assert overlap.any()

print("2. Overlap Detection: PASS")
print("Overlap pixels:", overlap.sum())


# 7. Blending Width 비교
for width in [0, 10, 50, 200, None]:

    result, mask = alpha_blend(
        warped1, warped2,
        mask1, mask2,
        width=width
    )

    assert np.array_equal(
        mask, mask1 | mask2
    )

    name = "whole" if width is None else width

    filename = f"blending_{name}.jpg"

    assert cv2.imwrite(filename, result)

    print("Width:", name)
    print("Saved:", filename)


print("3. Image Blending: PASS")
print("4. Visualization: PASS")