import cv2
import numpy as np

from src.SIFT import sift_features
from src.matching import match_descriptors


# 1. 간단한 Matching 검증
a = np.array([[0.0, 0.0]])

b = np.array([
    [0.3, 0.0],
    [0.5, 0.0],
    [0.9, 0.0]
])

matches = match_descriptors(a, b, ratio=0.75)

assert np.array_equal(matches, [[0, 0]])

print("1. Nearest Neighbor Matching: PASS")


# 2. Ratio Test 검증
matches = match_descriptors(a, b, ratio=0.5)

assert len(matches) == 0

print("2. Ratio Test: PASS")


# 3. 실제 이미지 불러오기
img1 = cv2.imread("set1_frames/frame_000.jpg")
img2 = cv2.imread("set1_frames/frame_001.jpg")

if img1 is None or img2 is None:
    raise FileNotFoundError("이미지 경로 확인")

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)


# 4. SIFT 특징점 및 Descriptor
xy1, desc1 = sift_features(gray1)
xy2, desc2 = sift_features(gray2)

print("Image 1 Descriptor:", desc1.shape)
print("Image 2 Descriptor:", desc2.shape)


# 5. 실제 이미지 Matching
matches = match_descriptors(
    desc1, desc2, ratio=0.75
)

assert matches.ndim == 2
assert matches.shape[1] == 2
assert len(matches) > 0

print("3. Image Matching: PASS")
print("Matches:", len(matches))


# 6. Ratio Test 비교
for ratio in [None, 0.6, 0.75, 0.9]:

    m = match_descriptors(
        desc1, desc2, ratio=ratio
    )

    print("Ratio:", ratio, "Matches:", len(m))


# 7. Matching 시각화
result = np.hstack((img1, img2))

width = img1.shape[1]

for i, j in matches[:100]:

    x1, y1 = xy1[i]
    x2, y2 = xy2[j]

    p1 = (int(x1), int(y1))
    p2 = (int(x2) + width, int(y2))

    cv2.circle(result, p1, 3, (0, 0, 255), -1)
    cv2.circle(result, p2, 3, (0, 0, 255), -1)

    cv2.line(
        result, p1, p2, (0, 255, 0), 1
    )

assert cv2.imwrite("matching_result.jpg", result)

print("4. Visualization: PASS")
print("결과 이미지: matching_result.jpg")