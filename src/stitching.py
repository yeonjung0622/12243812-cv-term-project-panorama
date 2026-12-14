import cv2
import numpy as np

from src.SIFT import sift_features
from src.matching import match_descriptors
from src.ransac import ransac_homography
from src.homography import reprojection_errors

from src.warping import (
    compute_canvas,
    inverse_warping
)

from src.blending import alpha_blend

def estimate_pairwise_homographies(
        images, ratio=0.75, 
        iterations=500, threshold=3.0, 
        normalize=True, refit=True, seed=0):

    features=[]

    for image in images:
        gray=cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        xy, desc = sift_features(gray)
        features.append((xy, desc))
    
    pair_h=[]
    stats=[]

    for i in range(len(images)-1):
        xy1, desc1 = features[i]
        xy2, desc2 = features[i+1]

        matches=match_descriptors(
            desc1, desc2, ratio=ratio 
        )

        if len(matches) < 4: 
            raise ValueError(
                f"Not enough matches: {i}-{i+1}"
            )

        pts1=xy1[matches[:, 0]]
        pts2=xy2[matches[:, 1]]

        H, mask = ransac_homography(
            pts1, pts2,
            iterations=iterations,
            threshold=threshold,
            normalize=normalize,
            refit=refit,
            seed=seed
        )

        pair_h.append(H)
        errors = reprojection_errors(
            pts1, pts2, H
        )

        stats.append({
            "pair": f"{i}-{i+1}",
            "matches": len(matches),
            "inliers": int(mask.sum()),
            "outliers": int((~mask).sum()),
            "inlier_ratio": float(mask.mean()),
            "mean_error": float(
                errors[mask].mean()
            )
        })

    return pair_h, stats

def chain_homographies(pair_h, ref_index):

    n = len(pair_h) + 1

    if not 0 <= ref_index < n:
        raise ValueError("Invalid reference index")

    G = [None] * n

    G[ref_index] = np.eye(3)

    # Reference 왼쪽 프레임
    for i in range(ref_index-1, -1, -1):

        G[i] = G[i+1] @ pair_h[i]

    # Reference 오른쪽 프레임
    for i in range(ref_index+1, n):

        G[i] = (
            G[i-1]
            @ np.linalg.inv(pair_h[i-1])
        )

    return G

def stitch_panorama(images, pair_h,
                    reference='middle',
                    width=50, max_canvas_pixels=8000000):
    n=len(images)
    if n<2 or len(pair_h) != n-1:
        raise ValueError("Invalid images or homographies")
    if reference == 'first':

        ref_index = 0

    elif reference == 'middle':

        ref_index = n // 2

    else:
        raise ValueError("Unknown reference")

    # 2. Homography Chaining
    transforms = chain_homographies(
        pair_h, ref_index
    )

    # 3. 전체 Canvas 계산
    T, out_shape = compute_canvas(
        images, transforms
    )

    if int(out_shape[0])*int(out_shape[1]) > max_canvas_pixels:
        raise ValueError("Canvas is too large")

    # 4. 초기 Panorama
    panorama = np.zeros(
        tuple(out_shape) + images[0].shape[2:],
        dtype=images[0].dtype
    )

    pano_mask = np.zeros(
        out_shape, dtype=bool
    )

    # 5. 모든 프레임 Warping 및 Blending
    for image, H in zip(images, transforms):

        warped, mask = inverse_warping(
            image, T @ H, out_shape,
            method='bilinear'
        )

        panorama, pano_mask = alpha_blend(
            panorama, warped,
            pano_mask, mask,
            width=width
        )

    return panorama, pano_mask, transforms
      