import numpy as np 

from src.homography import (
    compute_homography, 
    reprojection_errors
)

def ransac_homography(src_pts, dst_pts,
                      iterations=500, threshold=3.0, 
                      normalize=True, refit=True, seed=0):
    src_pts = np.asarray(
        src_pts, dtype=np.float64
    )

    dst_pts = np.asarray(
        dst_pts,dtype=np.float64
    )

    if (src_pts.shape != dst_pts.shape
            or src_pts.ndim != 2
            or src_pts.shape[1] != 2
            or len(src_pts) < 4):

            raise ValueError(
                "At least 4 valid point pairs required"
            )

    if iterations< 1 or threshold <=0:
          raise ValueError("Invalid RANSAC parameters")
    rng = np.random.default_rng(seed) 

    best_H = None
    best_mask = None 
    best_count = 0
    best_error = np.inf 

    for _ in range(iterations):
        idx=rng.choice(
              len(src_pts), 4, replace=False
        )

        try:
              H=compute_homography(
                    src_pts[idx], 
                    dst_pts[idx], 
                    normalize=normalize
              )
        except (ValueError, np.linalg.LinAlgError):
              continue

        errors = reprojection_errors(
              src_pts, dst_pts, H 
        )

        mask = errors <=threshold

        count = int(mask.sum()) 

        if count < 4: 
              continue
        
        mean_error = errors[mask].mean()

        if(count>best_count or (count==best_count
                                and mean_error < best_error)):
              best_H=H
              best_mask=mask
              best_count=count
              best_error=mean_error

    if best_H is None:
              raise ValueError(
                    "RANSAC failed to find a valid model"
              )

    if refit:
              best_H=compute_homography(
                    src_pts[best_mask],
                    dst_pts[best_mask],
                    normalize=normalize
              )

              best_mask= reprojection_errors(
                    src_pts, dst_pts, best_H
              ) <=threshold

              if best_mask.sum() < 4: 
                    raise ValueError(
                        "Refitting produced fewer than 4 inliers"
                    )
    return best_H, best_mask 
      