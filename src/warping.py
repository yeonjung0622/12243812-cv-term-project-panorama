import numpy as np 

from src.homography import project_points
from src.img_processing import bilinear_interpolation

def compute_canvas(images, transforms):
    corners=[]

    for image, H in zip(images, transforms):
        h, w = image.shape[:2]

        pts=np.array([
            [0,0],
            [w-1, 0], 
            [w-1, h-1],
            [0, h-1]
        ], dtype=float)
        q=np.column_stack(
            (pts, np.ones(4))
        ) @ H[2] 

        if not (
            np.all(q>1e-12)
            or np.all(q<-1e-12)
        ):
            raise ValueError("Unbounded canvas")

        corners.append(
            project_points(pts, H) 
        )

    corners = np.vstack(corners)

    xmin, ymin = np.floor(
        corners.min(axis=0)
    ).astype(int)

    xmax, ymax = np.ceil(
        corners.max(axis=0)
    ).astype(int)

    T = np.array([
        [1, 0, -xmin],
        [0, 1, -ymin],
        [0, 0, 1]
    ], dtype=float)

    return T, (
        ymax-ymin+1,
        xmax-xmin+1
    )


def forward_warping(image, H, out_shape):
    h, w=image.shape[:2]
    oh, ow=out_shape

    yy,xx=np.indices((h,w))

    pts=np.column_stack(
        (xx.ravel(), yy.ravel())
    )

    dst=np.rint(
        project_points(pts, H)
    )

    x, y=dst.T
    valid=(
        np.isfinite(dst).all(axis=1)
        &(x>=0)
        &(x<ow)
        &(y>=0)
        &(y<oh) 
    )

    x=x[valid].astype(int) 
    y=y[valid].astype(int)

    out = np.zeros(
        (oh, ow) + image.shape[2:], 
        dtype=image.dtype
    )

    mask = np.zeros(
        (oh, ow), dtype=bool
    )

    out[y, x]=image[
        pts[valid, 1],
        pts[valid, 0]
    ]

    mask[y,x] = True 

    return out, mask 

def inverse_warping(image, H, out_shape,
                 method='bilinear'): 
    h, w=image.shape[:2]
    oh, ow=out_shape
    yy, xx=np.indices((oh, ow)) 

    pts=np.column_stack(
        (xx.ravel(), yy.ravel())
    )

    H_inv = np.linalg.inv(H)

    src=project_points(pts, H_inv)

    x, y=src.T
    eps=1e-8 

    valid=(
        np.isfinite(src).all(axis=1)
        & (x >= -eps)
        & (x <= w-1+eps)
        & (y >= -eps)
        & (y <= h-1+eps)
    )

    x = np.clip(x[valid], 0, w-1)
    y = np.clip(y[valid], 0, h-1)

    if method=='nearest':

        values = image[
            np.rint(y).astype(int),
            np.rint(x).astype(int)
        ]

    elif method == 'bilinear':

        values=bilinear_interpolation(
            image, x, y
        )

        if np.issubdtype(
            image.dtype, np.integer
        ):
            values = np.rint(values)

    else:
        raise ValueError(
            "Unknown interpolation method"
        )

    out=np.zeros(
        (oh, ow) + image.shape[2:],
        dtype=image.dtype
    )

    mask=valid.reshape(oh, ow)

    out[mask]=values

    return out, mask

def forward_bilinear_warping(image, H, out_shape):
    h, w = image.shape[:2]
    oh, ow = out_shape
    yy, xx = np.indices((h, w))
    dst = project_points(np.column_stack((xx.ravel(), yy.ravel())), H)
    good = (np.isfinite(dst).all(axis=1)
            & (dst[:, 0] > -1) & (dst[:, 0] < ow)
            & (dst[:, 1] > -1) & (dst[:, 1] < oh))
    x, y = dst[good].T
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    channels = int(np.prod(image.shape[2:])) if image.ndim > 2 else 1
    pixels = image.reshape(-1, channels)[good].astype(np.float64)
    sums = np.zeros((oh * ow, channels), dtype=np.float64)
    weights = np.zeros(oh * ow, dtype=np.float64)
    for ox, oy, weight in [(0, 0, (1-dx)*(1-dy)),
                           (1, 0, dx*(1-dy)),
                           (0, 1, (1-dx)*dy),
                           (1, 1, dx*dy)]:
        xi, yi = x0 + ox, y0 + oy
        valid = ((xi >= 0) & (xi < ow) & (yi >= 0) & (yi < oh)
                 & (weight > 1e-12))
        idx = yi[valid] * ow + xi[valid]
        wt = weight[valid]
        np.add.at(weights, idx, wt)
        np.add.at(sums, idx, pixels[valid] * wt[:, None])
    mask = weights > 1e-12
    out = np.zeros((oh * ow, channels), dtype=image.dtype)
    values = sums[mask] / weights[mask, None]
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        values = np.clip(np.rint(values), limits.min, limits.max)
    out[mask] = values
    return out.reshape((oh, ow) + image.shape[2:]), mask.reshape(oh, ow)