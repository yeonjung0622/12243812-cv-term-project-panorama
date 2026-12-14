
import numpy as np


# 이미지 정규화
def as_float_gray(gray):
    gray = np.asarray(gray)

    if np.issubdtype(gray.dtype, np.integer):
        return gray.astype(np.float32) / 255.0

    return gray.astype(np.float32)


# Gaussian Kernel 생성
def gaussian_kernel(sigma):
    r = int(np.ceil(3 * sigma))

    x = np.arange(-r, r+1)
    kernel = np.exp(-x**2 / (2 * sigma**2))

    return kernel / kernel.sum()


# Gaussian Blur
def gaussian_blur(image, sigma):
    image = np.asarray(image, dtype=np.float32)

    kernel = gaussian_kernel(sigma)
    r = len(kernel) // 2

    h, w = image.shape

    # 가로 방향 필터링
    padded = np.pad(
        image, ((0, 0), (r, r)),
        mode="reflect"
    )

    horizontal = sum(
        v * padded[:, i:i+w]
        for i, v in enumerate(kernel)
    )

    # 세로 방향 필터링
    padded = np.pad(
        horizontal, ((r, r), (0, 0)),
        mode="reflect"
    )

    vertical = sum(
        v * padded[i:i+h, :]
        for i, v in enumerate(kernel)
    )

    return vertical


# Gradient 계산
def compute_gradient(image):
    i_y, i_x = np.gradient(
        np.asarray(image, dtype=np.float32)
    )

    return i_x, i_y

def bilinear_interpolation(image, x, y):
    h, w = image.shape[:2]

    x = np.clip(x, 0, w-1)
    y = np.clip(y, 0, h-1)

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)

    x1 = np.minimum(x0+1, w-1)
    y1 = np.minimum(y0+1, h-1)

    dx = x-x0
    dy = y-y0

    if image.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]

    return (
        (1-dx)*(1-dy)*image[y0,x0]
        + dx*(1-dy)*image[y0,x1]
        + (1-dx)*dy*image[y1,x0]
        + dx*dy*image[y1,x1]
    )