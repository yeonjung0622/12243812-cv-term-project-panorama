import cv2
import numpy as np

from src.img_processing import (
    as_float_gray,
    gaussian_kernel,
    gaussian_blur,
    compute_gradient
)

from src.harris import (
    harris_response,
    harris_detector
)


# ==================================
# 1. 이미지 정규화 테스트
# ==================================

img = np.array([[0, 128, 255]], dtype=np.uint8)

result = as_float_gray(img)

assert result.dtype == np.float32
assert np.isclose(result[0, 0], 0.0)
assert np.isclose(result[0, 1], 128/255)
assert np.isclose(result[0, 2], 1.0)

print("1. Image normalization: PASS")


# ==================================
# 2. Gaussian Kernel 테스트
# ==================================

kernel = gaussian_kernel(1.0)

assert len(kernel) % 2 == 1
assert np.isclose(kernel.sum(), 1.0)

print("2. Gaussian Kernel: PASS")


# ==================================
# 3. Gaussian Blur 테스트
# ==================================

img = np.ones((10, 10), dtype=np.float32) * 100

blurred = gaussian_blur(img, 1.0)

assert blurred.shape == img.shape
assert np.allclose(blurred, img, atol=1e-4)

print("3. Gaussian Blur: PASS")


# ==================================
# 4. Gradient 테스트
# ==================================

img = np.array([
    [0, 10, 20],
    [10, 20, 30],
    [20, 30, 40]
], dtype=np.float32)

ix, iy = compute_gradient(img)

assert np.allclose(ix, 10)
assert np.allclose(iy, 10)

print("4. Gradient: PASS")


# ==================================
# 5. 실제 촬영 이미지 테스트
# ==================================

image = cv2.imread("set2_frames/frame_001.jpg")

if image is None:
    raise FileNotFoundError(
        "이미지 경로를 확인해주세요."
    )

gray = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)


# Harris Response 계산
response = harris_response(gray)

assert response.shape == gray.shape
assert np.isfinite(response).all()

print("5. Harris Response: PASS")


# ==================================
# 6. Harris Detector 테스트
# ==================================

keypoints = harris_detector(gray)

assert keypoints.ndim == 2
assert keypoints.shape[1] == 2

print("6. Harris Detector: PASS")
print("검출된 특징점 개수:", len(keypoints))


# ==================================
# 7. 특징점 시각화
# ==================================

result = image.copy()

for x, y in keypoints:

    cv2.circle(
        result,
        (int(x), int(y)),
        3,
        (0, 0, 255),
        -1
    )


cv2.imwrite("harris_result.jpg",result) 

print("7. Image visualization: PASS")
print("결과 이미지: harris_result1.jpg") 