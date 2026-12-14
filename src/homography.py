import numpy as np 

def normalize_points(points):

    points = np.asarray(points, dtype=np.float64)

    center = np.mean(points, axis=0)

    shifted = points - center

    mean_dist = np.mean(
        np.linalg.norm(shifted, axis=1)
    )

    if mean_dist < 1e-12:
        raise ValueError("Degenerate points")

    scale = np.sqrt(2) / mean_dist

    T = np.array([
        [scale, 0, -scale*center[0]],
        [0, scale, -scale*center[1]],
        [0, 0, 1]
    ])

    normalized = shifted * scale

    return normalized, T

def compute_homography(src_pts, dst_pts,
                       normalize=True):

    src_pts = np.asarray(
        src_pts, dtype=np.float64
    )

    dst_pts = np.asarray(
        dst_pts, dtype=np.float64
    )

    if (src_pts.shape != dst_pts.shape
        or src_pts.ndim != 2
        or src_pts.shape[1] != 2
        or len(src_pts) < 4):

        raise ValueError("Invalid point pairs")

    if normalize:

        src, T_src = normalize_points(src_pts)
        dst, T_dst = normalize_points(dst_pts)

    else:

        src = src_pts
        dst = dst_pts

        T_src = np.eye(3)
        T_dst = np.eye(3)

    A = []

    for (x, y), (xp, yp) in zip(src, dst):

        A.append([
            -x, -y, -1,
            0, 0, 0,
            x*xp, y*xp, xp
        ])

        A.append([
            0, 0, 0,
            -x, -y, -1,
            x*yp, y*yp, yp
        ])

    A = np.asarray(A)

    _, S, Vt = np.linalg.svd(
        A,
        full_matrices=(A.shape[0] < A.shape[1])
    )

    # 독립적인 방정식이 부족한 경우 제외
    if S[7] <= S[0] * 1e-12:
        raise ValueError("Degenerate configuration")

    h = Vt[-1]

    H = h.reshape(3, 3)

    # 원본 좌표계로 복원
    H = np.linalg.inv(T_dst) @ H @ T_src

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        H=H/np.linalg.norm(H) 

    return H

def project_points(points, H):
    points=np.asarray(
        points, dtype=np.float64
    )

    ones=np.ones((len(points), 1))

    homogeneous = np.hstack(
        (points, ones)  
    )

    projected=(H@homogeneous.T).T
    w=projected[:, 2]

    result = np.full(
        (len(points),2), np.nan 
    )

    valid = np.abs(w) > 1e-12

    result[valid] = (
        projected[valid, :2] 
        / w [valid, None] 
    )

    return result 

def reprojection_errors(src_pts, dst_pts, H):
    projected = project_points(src_pts, H)

    errors=np.linalg.norm(
        projected - dst_pts, axis=1
    )

    errors[~np.isfinite(errors)] = np.inf

    return errors 
