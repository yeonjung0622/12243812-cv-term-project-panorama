import cv2
import numpy as np

from src.SIFT import (
    build_gaussian_pyramid,
    build_dog_pyramid,
    detect_extrema,
    sift_features
)


image = cv2.imread(
    "set2_frames/frame_001.jpg"
)

if image is None:
    raise FileNotFoundError("이미지 경로 확인")

gray = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)


# 1. Gaussian Pyramid
pyramid = build_gaussian_pyramid(gray)

assert len(pyramid) >= 2

print("1. Gaussian Pyramid: PASS")

for i, levels in enumerate(pyramid):
    print("Octave:", i)
    print("Levels:", len(levels))
    print("Size:", levels[0].shape)


# 2. DoG
dogs = build_dog_pyramid(pyramid)

assert all(
    len(d) == len(g)-1
    for d,g in zip(dogs,pyramid)
)

print("2. DoG: PASS")


# 3. Extrema Detection
points = detect_extrema(dogs)

assert len(points) > 0

print("3. Extrema Detection: PASS")
print("Keypoints:", len(points))


# 4. SIFT Descriptor
xy, desc = sift_features(gray)

assert len(xy) == len(desc)
assert len(desc) > 0
assert desc.shape[1] == 128
assert np.isfinite(desc).all()

print("4. SIFT Descriptor: PASS")
print("Descriptor shape:", desc.shape)


# 5. Normalization
norms = np.linalg.norm(desc, axis=1)

assert np.allclose(norms, 1, atol=1e-5)

print("5. L2 Normalization: PASS")


# 6. 특징점 시각화
result = image.copy()

for x,y in xy:

    cv2.circle(
        result,
        (int(x), int(y)),
        3,
        (0,0,255),
        -1
    )

assert cv2.imwrite("sift_result2.jpg",result)

print("6. Visualization: PASS")
print("결과 이미지: sift_result2.jpg")