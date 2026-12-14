import cv2
import numpy as np

from src.SIFT import sift_features
from src.matching import match_descriptors
from src.ransac import ransac_homography

from src.warping import (
    compute_canvas,
    forward_warping,
    inverse_warping
)


# 1. 테스트용 이미지
image = np.arange(
    16, dtype=np.uint8
).reshape(4, 4)

H = np.eye(3)


# 2. Forward Warping 검증
warped, mask = forward_warping(
    image, H, (4, 4)
)

assert np.array_equal(warped, image)
assert mask.all()

print("1. Forward Warping: PASS")


# 3. Inverse Warping 검증
warped, mask = inverse_warping(
    image, H, (4, 4)
)

assert np.array_equal(warped, image)
assert mask.all()

print("2. Inverse Warping: PASS")


# 4. 확대 변환 및 Hole 검증
H = np.array([
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 1]
], dtype=float)

forward, fm = forward_warping(
    image, H, (7, 7)
)

inverse, im = inverse_warping(
    image, H, (7, 7)
)

assert fm.sum() == 16
assert im.sum() == 49

print("3. Hole Test: PASS")
print("Forward holes:", (~fm).sum())
print("Inverse holes:", (~im).sum())


# 5. 실제 이미지 불러오기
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


# 6. SIFT + Matching + RANSAC
xy1, desc1 = sift_features(gray1)
xy2, desc2 = sift_features(gray2)

matches = match_descriptors(
    desc1, desc2
)

pts1 = xy1[matches[:, 0]]
pts2 = xy2[matches[:, 1]]

H, mask = ransac_homography(
    pts1, pts2
)


# 7. Canvas 계산
T, out_shape = compute_canvas(
    [img1, img2],
    [H, np.eye(3)]
)

print("4. Canvas Calculation: PASS")
print("Canvas size:", out_shape)


# 8. Forward Warping
forward, fm = forward_warping(
    img1, T @ H, out_shape
)

assert fm.any()
assert cv2.imwrite(
    "forward_result.jpg", forward
)


# 9. Inverse + Nearest
nearest, nm = inverse_warping(
    img1, T @ H, out_shape,
    method='nearest'
)

assert nm.any()
assert cv2.imwrite(
    "inverse_nearest.jpg", nearest
)


# 10. Inverse + Bilinear
bilinear, bm = inverse_warping(
    img1, T @ H, out_shape,
    method='bilinear'
)

assert bm.any()
assert cv2.imwrite(
    "inverse_bilinear.jpg", bilinear
)

print("5. Image Warping: PASS")


# 11. Hole 개수 비교
holes = bm & (~fm)

print("Forward holes:", holes.sum())

print(
    "Forward hole ratio:",
    holes.sum() / bm.sum()
)


# 12. 두 번째 이미지도 같은 Canvas에 배치
reference, rm = inverse_warping(
    img2, T, out_shape
)

assert cv2.imwrite(
    "reference_result.jpg", reference
)

# 임시 합성 (아직 Blending 아님)
preview = bilinear.copy()
preview[rm] = reference[rm]

assert cv2.imwrite(
    "warp_preview.jpg", preview
)

print("6. Visualization: PASS")