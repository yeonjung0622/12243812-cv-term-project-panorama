import numpy as np

from src.img_processing import (
    compute_gradient,
    as_float_gray,
    gaussian_blur
)


def harris_response(gray, k=0.04, sigma=1.5):
    i_x, i_y = compute_gradient(as_float_gray(gray))

    xx = gaussian_blur(i_x*i_x, sigma)
    yy = gaussian_blur(i_y*i_y, sigma)
    xy = gaussian_blur(i_x*i_y, sigma)

    return xx*yy - xy*xy - k*(xx+yy)**2


def harris_detector(gray, k=0.04, threshold=0.01, max_pointers=1800):
    r = harris_response(gray, k)

    p = np.pad(r, 1, constant_values=np.inf)

    local = np.lib.stride_tricks.sliding_window_view(
        p, (3,3)
    ).max(axis=(-2,-1))

    y, x = np.where(
        (r > 0)
        & (r > threshold*r.max())
        & (r == local)
    )

    order = np.argsort(-r[y,x], kind='stable')[:max_pointers]

    return np.column_stack((x[order], y[order]))