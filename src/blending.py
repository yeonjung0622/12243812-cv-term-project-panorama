import numpy as np

def alpha_blend(img1, img2, mask1, mask2,
                width=50):
    if width is not None and width<0:
        raise ValueError("Invalid blending width")

    overlap = mask1 & mask2
    out=img1.copy()

    out[~mask1&mask2]=img2[~mask1&mask2]
    out[~(mask1 | mask2)] =0

    if not overlap.any():
        return out, mask1 | mask2 

    cols1=np.where(mask1.any(axis=0))[0]
    cols2=np.where(mask2.any(axis=0))[0]

    first_left = (
        cols1[0]+cols1[-1]
        <=cols2[0]+cols2[-1]
    )

    for y in np.where(overlap.any(axis=1))[0]:
        xs=np.where(overlap[y])[0]
        left, right = xs[0], xs[-1] 

        center = (left+right) /2 
        if width==0:
            alpha = (xs<center).astype(float)
        elif left == right:
            alpha=np.full(len(xs), 0.5)
        else:
            band=( right-left if width is None
                  else min(width, right-left))
            start=center-band/2

            alpha = np.clip(
                1-(xs-start)/band, 0, 1
            )
        if not first_left:
            alpha=1-alpha

        # RGB 이미지 처리
        if img1.ndim==3:
            alpha=alpha[:, None]

        #Alpha Blending
        values=(
            alpha * img1[y, xs]
            + (1-alpha) * img2[y, xs]
        )

        if np.issubdtype(out.dtype, np.integer):
            values = np.rint(values)

        out[y, xs]=values

    return out, mask1|mask2