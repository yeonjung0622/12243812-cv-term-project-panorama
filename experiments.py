import cv2
import numpy as np
import json
import csv
import argparse

from pathlib import Path
from time import perf_counter

from src.SIFT import sift_features
from src.matching import match_descriptors
from src.ransac import ransac_homography

from src.warping import (
    compute_canvas,
    forward_warping,
    forward_bilinear_warping,
    inverse_warping
)

from src.stitching import (
    estimate_pairwise_homographies
)

from test_pairs import (
    downscaled_copy,
    rotated_copy,
    correct_matches
)

from src.homography import (
    project_points,
    reprojection_errors
)

# E6에 필요한 함수
from src.blending import alpha_blend

from shutil import copyfile
from select_checkpoints import select_checkpoints
from src.img_processing import bilinear_interpolation
from src.stitching import chain_homographies

from src.stitching import stitch_panorama

from src.stitching import stitch_panorama
from src.homography import reprojection_errors

def evaluate_matches(xy1, xy2, matches, T):

    correct = correct_matches(
        xy1, xy2, matches, T, tol=2
    )

    total = len(matches)
    n_correct = int(correct.sum())

    precision = (
        n_correct / total
        if total > 0 else None
    )

    return total, n_correct, precision, correct

def save_matching_image(gray1, gray2,
                        xy1, xy2, matches,
                        correct, filename):

    h1, w1 = gray1.shape
    h2, w2 = gray2.shape

    result = np.zeros(
        (max(h1, h2), w1+w2, 3),
        dtype=np.uint8
    )

    result[:h1, :w1] = cv2.cvtColor(
        gray1, cv2.COLOR_GRAY2BGR
    )

    result[:h2, w1:] = cv2.cvtColor(
        gray2, cv2.COLOR_GRAY2BGR
    )

    for k, (i, j) in enumerate(matches[:100]):

        x1, y1 = xy1[i]
        x2, y2 = xy2[j]

        p1 = (int(x1), int(y1))
        p2 = (int(x2)+w1, int(y2))

        color = (
            (0, 255, 0) if correct[k]
            else (0, 0, 255)
        )

        cv2.line(
            result, p1, p2, color, 1
        )

    if not cv2.imwrite(str(filename), result):
        raise IOError("Image saving failed")


def experiment_e1a():

    output = Path("results/E1a")
    output.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    rows = []

    # 특징점 중복 계산 방지
    features = {}

    for detector in ["harris", "sift"]:

        for i, gray in enumerate(images):

            features[detector, i] = sift_features(
                gray, detector=detector
            )

    # 1. 인접 프레임 비교
    for i in range(len(images)-1):

        candidates = {}
        src_all = []
        dst_all = []

        for detector in ["harris", "sift"]:

            xy1, desc1 = features[detector, i]
            xy2, desc2 = features[detector, i+1]

            matches = match_descriptors(
                desc1, desc2, ratio=0.75
            )

            candidates[detector] = (
                xy1, xy2, matches
            )

            src_all.append(xy1[matches[:, 0]])
            dst_all.append(xy2[matches[:, 1]])

        # 두 Detector가 공유하는 평가용 H
        T, _ = ransac_homography(
            np.vstack(src_all),
            np.vstack(dst_all),
            iterations=500,
            threshold=3.0
        )

        for detector in ["harris", "sift"]:

            xy1, xy2, matches = candidates[detector]

            total, nc, precision, correct = (
                evaluate_matches(
                    xy1, xy2, matches, T
                )
            )

            rows.append({
                "condition": f"adjacent_{i}-{i+1}",
                "detector": detector,
                "keypoints1": len(xy1),
                "keypoints2": len(xy2),
                "matches": total,
                "correct_matches": nc,
                "precision": precision,
                "ground_truth": "estimated"
            })

            save_matching_image(
                images[i], images[i+1],
                xy1, xy2, matches, correct,
                output / f"{detector}_{i}-{i+1}.jpg"
            )

    # 2. 이미지 축소 비교
    gray=images[0]

    for factor in [1.5, 2, 3]:

        small, T = downscaled_copy(
            gray, factor
        )

        for detector in ["harris", "sift"]:

            xy1, desc1=features[detector, 0]

            xy2, desc2 = sift_features(
                small, detector=detector
            )

            matches=match_descriptors(
                desc1, desc2, ratio=0.75
            )

            total, nc, precision, correct = (
                evaluate_matches(
                    xy1, xy2, matches, T
                )
            )

            rows.append({
                "condition": f"downscale_{factor}",
                "detector": detector,
                "keypoints1": len(xy1),
                "keypoints2": len(xy2),
                "matches": total,
                "correct_matches": nc,
                "precision": precision,
                "ground_truth": "known"
            })

            save_matching_image(
                gray, small,
                xy1, xy2, matches, correct,
                output / f"{detector}_{factor}.jpg"
            )

    # 3. 실험 결과 출력
    for row in rows:
        print(row)

    # 4. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 5. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("E1a completed")
    print("Results saved:", output)


def experiment_e1b(baseline_only=False):

    output = Path(
        "results/E1b_baseline"
        if baseline_only
        else "results/E1b"
    )

    output.mkdir(
        parents=True, exist_ok=True
    )

    gray = cv2.imread(
        "set1_frames/frame_000.jpg",
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        raise FileNotFoundError("Check image path")

    # 1. 실험 이미지 생성
    conditions = []

    for factor in [1.5, 2, 3]:

        small, T = downscaled_copy(
            gray, factor
        )

        conditions.append(
            (f"downscale_{factor}", small, T)
        )

    for angle in [15, 30, 90]:

        rotated, T = rotated_copy(
            gray, angle
        )

        conditions.append(
            (f"rotate_{angle}", rotated, T)
        )

    # 2. 개선 기능 조합
    # 순서: Scale, Gaussian, Clipping
    versions = [
        ("baseline", False, False, False),
        ("scale", True, False, False),
        ("scale_gaussian", True, True, False),
        ("full", True, True, True),
        ("without_scale", False, True, True),
        ("without_gaussian", True, False, True),
        ("without_clipping", True, True, False)
    ]

    if baseline_only:
        versions = versions[:1]

    rows = []
    cache = {}

    # 3. 각 버전별 실험
    for name, scale, gaussian, clip in versions:

        flags = (scale, gaussian, clip)

        print("\nVersion:", name)

        # 동일한 조합은 결과 재사용
        if flags in cache:

            for row in cache[flags]:
                rows.append(
                    dict(row, version=name)
                )

            continue

        options = {
            "scale_window": scale,
            "gaussian_weight": gaussian,
            "clipping": clip
        }

        xy1, desc1 = sift_features(
            gray, **options
        )

        stage_rows = []

        for condition, target, T in conditions:

            xy2, desc2 = sift_features(
                target, **options
            )

            matches = match_descriptors(
                desc1, desc2,
                ratio=0.75
            )

            total, nc, precision, correct = (
                evaluate_matches(
                    xy1, xy2, matches, T
                )
            )

            row = {
                "version": name,
                "condition": condition,
                "scale_window": scale,
                "gaussian_weight": gaussian,
                "clipping": clip,
                "keypoints1": len(xy1),
                "keypoints2": len(xy2),
                "matches": total,
                "correct_matches": nc,
                "precision": precision
            }

            rows.append(row)
            stage_rows.append(row)

            print(
                condition,
                "Matches:", total,
                "Correct:", nc,
                "Precision:", precision
            )

            # Baseline과 Full Model 시각화
            if name in ["baseline", "full"]:

                save_matching_image(
                    gray, target,
                    xy1, xy2, matches,
                    correct,
                    output / f"{name}_{condition}.jpg"
                )

        cache[flags] = stage_rows

    # 4. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 5. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE1b completed")
    print("Results saved:", output)

def required_ransac_iterations(
        inlier_ratio, confidence=0.99,
        sample_size=4):

    w = inlier_ratio

    if w <= 0:
        return None

    if w >= 1:
        return 1

    N = np.log(1-confidence) / np.log1p(
        -(w**sample_size)
    )

    return int(np.ceil(N))

def experiment_e2():

    output = Path("results/E2")

    output.mkdir(
        parents=True, exist_ok=True
    )

    # 1. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 2. SIFT 특징점 계산
    features = [
        sift_features(gray)
        for gray in images
    ]

    rows = []

    # 3. 인접 프레임 비교
    for i in range(len(images)-1):

        xy1, desc1 = features[i]
        xy2, desc2 = features[i+1]

        print("\nPair:", f"{i}-{i+1}")

        # 4. Ratio Threshold 변경
        for ratio in [None, 0.6, 0.75, 0.9]:

            name = (
                "off" if ratio is None
                else str(ratio)
            )

            matches = match_descriptors(
                desc1, desc2, ratio=ratio
            )

            pts1 = xy1[matches[:, 0]]
            pts2 = xy2[matches[:, 1]]

            # 5. 결과 초기화
            row = {
                "pair": f"{i}-{i+1}",
                "ratio": name,
                "matches": len(matches),
                "inliers": None,
                "outliers": None,
                "inlier_ratio": None,
                "required_iterations": None,
                "status": "failed"
            }

            if len(matches) >= 4:

                try:

                    H, mask = ransac_homography(
                        pts1, pts2,
                        iterations=500,
                        threshold=3.0,
                        normalize=True,
                        refit=True,
                        seed=0
                    )

                except (ValueError,
                        np.linalg.LinAlgError) as e:

                    print("RANSAC failed:", e)

                else:

                    w = float(mask.mean())

                    required = (
                        required_ransac_iterations(w)
                    )

                    row.update({
                        "inliers": int(mask.sum()),
                        "outliers": int((~mask).sum()),
                        "inlier_ratio": w,
                        "required_iterations": required,
                        "status": "success"
                    })

                    # 6. 결과 시각화
                    save_matching_image(
                        images[i], images[i+1],
                        xy1, xy2, matches, mask,
                        output / f"pair_{i}-{i+1}_ratio_{name}.jpg"
                    )

            rows.append(row)

            print(row)

    # 7. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 8. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE2 completed")
    print("Results saved:", output)

def experiment_e3():

    output = Path("results/E3")

    output.mkdir(
        parents=True, exist_ok=True
    )

    # 1. 수작업 대응점 불러오기
    with open(
        "checkpoints.json",
        encoding="utf-8"
    ) as f:

        checkpoints = json.load(f)

    # 2. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 3. SIFT 특징점 계산
    features = [
        sift_features(gray)
        for gray in images
    ]

    # 4. 실험 조건
    # 이름, Normalization, Refitting
    conditions = [
        ("4point", False, False),
        ("4point_normalized", True, False),
        ("all_inlier", False, True),
        ("all_inlier_normalized", True, True)
    ]

    rows = []

    for i in range(len(images)-1):

        pair = f"{i}-{i+1}"

        check = np.asarray(
            checkpoints[pair],
            dtype=np.float64
        )

        if check.shape != (5, 4):
            raise ValueError(
                f"Invalid checkpoints: {pair}"
            )

        check1 = check[:, :2]
        check2 = check[:, 2:]

        # 5. 자동 Matching
        xy1, desc1 = features[i]
        xy2, desc2 = features[i+1]

        matches = match_descriptors(
            desc1, desc2,
            ratio=0.75
        )

        pts1 = xy1[matches[:, 0]]
        pts2 = xy2[matches[:, 1]]

        # Check Point 주변의 대응점은
        # Homography 계산에서 제외
        d1 = np.linalg.norm(
            pts1[:, None, :]
            - check1[None, :, :],
            axis=2
        )

        d2 = np.linalg.norm(
            pts2[:, None, :]
            - check2[None, :, :],
            axis=2
        )

        keep = (
            (d1.min(axis=1) >= 5)
            & (d2.min(axis=1) >= 5)
        )

        pts1 = pts1[keep]
        pts2 = pts2[keep]

        print("\nPair:", pair)
        print("Fitting matches:", len(pts1))

        # 6. 네 가지 조건 비교
        for name, normalize, refit in conditions:

            row = {
                "pair": pair,
                "method": name,
                "normalization": normalize,
                "refitting": refit,
                "fitting_matches": len(pts1),
                "inliers": None,
                "mean_error": None,
                "rmse": None,
                "max_error": None,
                "status": "failed"
            }

            for k in range(5):
                row[f"point_{k+1}"] = None

            try:

                H, mask = ransac_homography(
                    pts1, pts2,
                    iterations=500,
                    threshold=3.0,
                    normalize=normalize,
                    refit=refit,
                    seed=0
                )

                # 7. 독립 대응점 오차 계산
                errors = reprojection_errors(
                    check1, check2, H
                )

                if not np.isfinite(errors).all():
                    raise ValueError(
                        "Invalid reprojection"
                    )

            except (ValueError,
                    np.linalg.LinAlgError) as e:

                row["status"] = str(e)

            else:

                row.update({
                    "inliers": int(mask.sum()),
                    "mean_error": float(errors.mean()),
                    "rmse": float(
                        np.sqrt(np.mean(errors**2))
                    ),
                    "max_error": float(errors.max()),
                    "status": "success"
                })

                for k, error in enumerate(errors):

                    row[f"point_{k+1}"] = float(error)

                # 8. 예측 좌표 시각화
                predicted = project_points(
                    check1, H
                )

                result = cv2.cvtColor(
                    images[i+1],
                    cv2.COLOR_GRAY2BGR
                )

                for k in range(5):

                    actual = tuple(
                        np.rint(check2[k]).astype(int)
                    )

                    pred = tuple(
                        np.rint(predicted[k]).astype(int)
                    )

                    cv2.circle(
                        result, actual,
                        5, (0, 255, 0), 2
                    )

                    cv2.circle(
                        result, pred,
                        3, (0, 0, 255), -1
                    )

                    cv2.line(
                        result, actual, pred,
                        (0, 255, 255), 1
                    )

                    cv2.putText(
                        result,
                        f"{errors[k]:.2f}px",
                        (actual[0]+10, actual[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1
                    )

                cv2.imwrite(
                    str(output / f"{pair}_{name}.jpg"),
                    result
                )

            rows.append(row)

            print(row)

    # 9. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 10. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE3 completed")
    print("Results saved:", output)

def experiment_e4():

    output = Path("results/E4")
    output.mkdir(parents=True, exist_ok=True)

    # 1. Checkpoints 불러오기
    with open("checkpoints.json",
              encoding="utf-8") as f:

        checkpoints = json.load(f)

    # 2. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 모든 Checkpoint 저장 여부 확인
    for i in range(len(images)-1):

        pair = f"{i}-{i+1}"

        check = np.asarray(
            checkpoints.get(pair, [])
        )

        if check.shape != (5, 4):
            raise ValueError(
                f"Invalid checkpoints: {pair}"
            )

    # 3. SIFT 특징점 계산
    features = [
        sift_features(gray)
        for gray in images
    ]

    rows = []
    raw_rows = []

    # 4. 인접 프레임 비교
    for i in range(len(images)-1):

        pair = f"{i}-{i+1}"

        check = np.asarray(
            checkpoints[pair],
            dtype=np.float64
        )

        check1 = check[:, :2]
        check2 = check[:, 2:]

        xy1, desc1 = features[i]
        xy2, desc2 = features[i+1]

        matches = match_descriptors(
            desc1, desc2, ratio=0.75
        )

        pts1 = xy1[matches[:, 0]]
        pts2 = xy2[matches[:, 1]]

        # E3와 동일하게 Checkpoint 주변 제외
        d1 = np.linalg.norm(
            pts1[:, None, :]
            - check1[None, :, :],
            axis=2
        )

        d2 = np.linalg.norm(
            pts2[:, None, :]
            - check2[None, :, :],
            axis=2
        )

        keep = (
            (d1.min(axis=1) >= 5)
            & (d2.min(axis=1) >= 5)
        )

        pts1 = pts1[keep]
        pts2 = pts2[keep]
        matches = matches[keep]

        print("\nPair:", pair)

        # 5. RANSAC 파라미터 변경
        for iterations in [20, 100, 500]:

            for threshold in [1, 3, 10]:

                errors = []
                inliers = []
                ratios = []
                runtimes = []

                # 6. 각 조건을 10번 반복
                for seed in range(10):

                    row = {
                        "pair": pair,
                        "iterations": iterations,
                        "threshold": threshold,
                        "seed": seed,
                        "matches": len(pts1),
                        "inliers": None,
                        "inlier_ratio": None,
                        "mean_error": None,
                        "runtime": None,
                        "status": "failed"
                    }

                    start = perf_counter()

                    try:

                        H, mask = ransac_homography(
                            pts1, pts2,
                            iterations=iterations,
                            threshold=threshold,
                            normalize=True,
                            refit=True,
                            seed=seed
                        )

                        elapsed = perf_counter() - start

                        e = reprojection_errors(
                            check1, check2, H
                        )

                        if not np.isfinite(e).all():
                            raise ValueError(
                                "Invalid reprojection"
                            )

                    except (ValueError,
                            np.linalg.LinAlgError) as err:

                        row["status"] = str(err)

                    else:

                        mean_e = float(e.mean())
                        n = int(mask.sum())
                        w = float(mask.mean())

                        errors.append(mean_e)
                        inliers.append(n)
                        ratios.append(w)
                        runtimes.append(elapsed)

                        row.update({
                            "inliers": n,
                            "inlier_ratio": w,
                            "mean_error": mean_e,
                            "runtime": elapsed,
                            "status": "success"
                        })

                        # Seed 0 결과 시각화
                        if seed == 0:

                            save_matching_image(
                                images[i],
                                images[i+1],
                                xy1, xy2,
                                matches, mask,
                                output / (
                                    f"{pair}_"
                                    f"N{iterations}_"
                                    f"T{threshold}.jpg"
                                )
                            )

                    raw_rows.append(row)

                # 7. 10번 실행 결과 통계
                summary = {
                    "pair": pair,
                    "iterations": iterations,
                    "threshold": threshold,
                    "success_runs": len(errors),
                    "failed_runs": 10-len(errors),

                    "mean_inliers":
                        float(np.mean(inliers))
                        if inliers else None,

                    "inlier_variance": float(np.var(inliers)) if inliers else None,
                    "inlier_std": float(np.std(inliers)) if inliers else None,

                    "mean_inlier_ratio":
                        float(np.mean(ratios))
                        if ratios else None,

                    "mean_error":
                        float(np.mean(errors))
                        if errors else None,

                    "error_variance":
                        float(np.var(errors))
                        if errors else None,

                    "error_std":
                        float(np.std(errors))
                        if errors else None,

                    "mean_runtime":
                        float(np.mean(runtimes))
                        if runtimes else None
                }

                rows.append(summary)

                print(summary)

    # 8. 결과 저장
    for filename, data in [
        ("stats", rows),
        ("raw_stats", raw_rows)
    ]:

        with open(
            output / f"{filename}.json",
            "w", encoding="utf-8"
        ) as f:

            json.dump(data, f, indent=4)

        with open(
            output / f"{filename}.csv",
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=data[0].keys()
            )

            writer.writeheader()
            writer.writerows(data)

    print("\nE4 completed")
    print("Results saved:", output)

def summarize_e4_inliers():
    """Summarize the existing ten runs without rerunning RANSAC."""
    output = Path("results/E4")
    with open(output / "raw_stats.csv", newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    with open(output / "stats.json", encoding="utf-8") as f:
        rows = json.load(f)
    groups = {}
    for r in raw:
        key = (r["pair"], int(r["iterations"]), float(r["threshold"]))
        groups.setdefault(key, []).append(r)
    seen = set()
    for r in rows:
        key = (r["pair"], int(r["iterations"]), float(r["threshold"]))
        runs = groups[key]
        if len(runs) != 10 or {int(x["seed"]) for x in runs} != set(range(10)):
            raise ValueError(f"Expected seeds 0-9 for {key}")
        vals = [int(x["inliers"]) for x in runs if x["status"] == "success"]
        if len(vals) != r["success_runs"] or (vals and not np.isclose(np.mean(vals), r["mean_inliers"])):
            raise ValueError(f"E4 summary mismatch: {key}")
        r["inlier_variance"] = float(np.var(vals)) if vals else None
        r["inlier_std"] = float(np.std(vals)) if vals else None
        seen.add(key)
        print(key, "inlier_variance:", r["inlier_variance"])
    if seen != set(groups):
        raise ValueError("E4 summary/raw groups mismatch")
    with open(output / "stats.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=4)
    with open(output / "stats.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("E4 summary updated (existing raw runs retained)")


def experiment_e5():

    output = Path("results/E5")
    output.mkdir(parents=True, exist_ok=True)

    # 1. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p))
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 2. Homography 계산
    pair_h, _ = estimate_pairwise_homographies(
        images,
        ratio=0.75,
        iterations=500,
        threshold=3.0,
        normalize=True,
        refit=True,
        seed=0
    )

    rows = []

    # 3. 인접 프레임 비교
    for i, H in enumerate(pair_h):

        pair = f"{i}-{i+1}"

        source = images[i]
        target = images[i+1]

        # 동일한 Canvas 사용
        T, out_shape = compute_canvas(
            [source, target],
            [H, np.eye(3)]
        )

        transform = T @ H

        # 4. Forward Nearest
        start = perf_counter()

        forward, fm = forward_warping(
            source, transform, out_shape
        )

        forward_time = perf_counter() - start

        # Forward Bilinear
        start = perf_counter()
        forward_bilinear, fbm = forward_bilinear_warping(source, transform, out_shape)
        forward_bilinear_time = perf_counter() - start

        # 5. Inverse Nearest
        start = perf_counter()

        nearest, nm = inverse_warping(
            source, transform, out_shape,
            method="nearest"
        )

        nearest_time = perf_counter() - start

        # 6. Inverse Bilinear
        start = perf_counter()

        bilinear, bm = inverse_warping(
            source, transform, out_shape,
            method="bilinear"
        )

        bilinear_time = perf_counter() - start

        # 7. 유효 영역 기준
        valid_pixels = int(bm.sum())

        if valid_pixels == 0:
            raise ValueError("Empty valid region")

        methods = [
            ("forward_nearest",
             forward, fm, forward_time),

            ("forward_bilinear", forward_bilinear, fbm, forward_bilinear_time),

            ("inverse_nearest",
             nearest, nm, nearest_time),

            ("inverse_bilinear",
             bilinear, bm, bilinear_time)
        ]

        # 8. Hole 개수 및 비율 계산
        for name, image, mask, elapsed in methods:

            holes = bm & ~mask

            hole_pixels = int(holes.sum())

            row = {
                "pair": pair,
                "method": name,
                "canvas_height": int(out_shape[0]),
                "canvas_width": int(out_shape[1]),
                "valid_pixels": valid_pixels,
                "filled_pixels": int(mask.sum()),
                "hole_pixels": hole_pixels,
                "hole_ratio":
                    hole_pixels / valid_pixels,
                "runtime": elapsed
            }

            rows.append(row)

            print(row)

            # Warping 결과 저장
            cv2.imwrite(
                str(output / f"{pair}_{name}.png"),
                image
            )

            # Hole Mask 저장
            cv2.imwrite(
                str(output / f"{pair}_{name}_holes.png"),
                holes.astype(np.uint8) * 255
            )

    # 9. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 10. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE5 completed")
    print("Results saved:", output)

def measure_seam(image, overlap):

    differences = []

    for y in np.where(overlap.any(axis=1))[0]:

        xs = np.where(overlap[y])[0]

        if len(xs) < 2:
            continue

        center = (xs[0] + xs[-1]) / 2
        x = int(np.ceil(center))

        if overlap[y, x-1] and overlap[y, x]:

            left = image[y, x-1].astype(float)
            right = image[y, x].astype(float)

            diff = np.abs(left-right).mean()

            differences.append(diff)

    if not differences:
        return None

    return float(np.mean(differences))


def experiment_e6():

    output = Path("results/E6")
    output.mkdir(parents=True, exist_ok=True)

    # 1. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p))
        for p in paths
    ]

    if len(images) < 2 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 2. Homography 계산
    pair_h, _ = estimate_pairwise_homographies(
        images,
        ratio=0.75,
        iterations=500,
        threshold=3.0,
        normalize=True,
        refit=True,
        seed=0
    )

    rows = []

    # 3. 인접 프레임 비교
    for i, H in enumerate(pair_h):

        pair = f"{i}-{i+1}"

        source = images[i]
        target = images[i+1]

        T, out_shape = compute_canvas(
            [source, target],
            [H, np.eye(3)]
        )

        # 4. Inverse Bilinear Warping
        warped1, mask1 = inverse_warping(
            source, T @ H, out_shape,
            method="bilinear"
        )

        warped2, mask2 = inverse_warping(
            target, T, out_shape,
            method="bilinear"
        )

        overlap = mask1 & mask2

        overlap_pixels = int(overlap.sum())

        if overlap_pixels == 0:
            raise ValueError("No overlap region")

        # 확대 비교용 영역 설정
        ys, xs = np.where(overlap)

        cx = int(np.median(xs))
        cy = int(np.median(ys))

        x0 = max(0, cx-250)
        x1 = min(out_shape[1], cx+250)

        y0 = max(0, cy-200)
        y1 = min(out_shape[0], cy+200)

        print("\nPair:", pair)

        # 5. Blending Width 변경
        for width in [0, 10, 50, 200, None]:

            name = (
                "whole" if width is None
                else str(width)
            )

            start = perf_counter()

            blended, mask = alpha_blend(
                warped1, warped2,
                mask1, mask2,
                width=width
            )

            elapsed = perf_counter() - start

            # 6. Seam 측정
            seam_jump = measure_seam(
                blended, overlap
            )

            row = {
                "pair": pair,
                "width": name,
                "overlap_pixels": overlap_pixels,
                "valid_pixels": int(mask.sum()),
                "seam_jump": seam_jump,
                "runtime": elapsed
            }

            rows.append(row)

            print(row)

            # 7. 전체 결과 저장
            cv2.imwrite(
                str(output / f"{pair}_width_{name}.png"),
                blended
            )

            # 8. 확대 비교용 이미지 저장
            crop = blended[y0:y1, x0:x1]

            cv2.imwrite(
                str(output / f"{pair}_width_{name}_crop.png"),
                crop
            )

    # 9. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 10. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE6 completed")
    print("Results saved:", output)

def extract_e7_frames(video_path, folder, end=300):

    folder.mkdir(parents=True, exist_ok=True)

    ids = list(range(0, end+1, 5))

    paths = {
        i: folder / f"frame_{i:04d}.jpg"
        for i in ids
    }

    # 이미 추출했으면 재사용
    if all(p.exists() for p in paths.values()):
        return paths

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Cannot open video")

    try:

        for i in range(end+1):

            ret, frame = cap.read()

            if not ret:
                raise ValueError(
                    f"Cannot read frame {i}"
                )

            if i % 5 != 0:
                continue

            # 긴 변의 크기를 1280으로 설정
            h, w = frame.shape[:2]

            scale = min(1.0, 1280/max(h, w))

            nh = int(round(h*scale))
            nw = int(round(w*scale))

            if (nh, nw) != (h, w):

                xx, yy = np.meshgrid(
                    (np.arange(nw)+0.5)*w/nw-0.5,
                    (np.arange(nh)+0.5)*h/nh-0.5
                )

                frame = bilinear_interpolation(
                    frame, xx, yy
                )

                frame = np.clip(
                    np.rint(frame), 0, 255
                ).astype(np.uint8)

            if not cv2.imwrite(
                str(paths[i]), frame
            ):
                raise IOError("Frame saving failed")

    finally:

        cap.release()

    return paths

def experiment_e7():

    output = Path("results/E7")
    output.mkdir(parents=True, exist_ok=True)

    end = 300

    # 1. 영상에서 프레임 추출
    paths = extract_e7_frames(
        "set1.mp4",
        output / "frames",
        end=end
    )

    # 2. 첫 프레임과 마지막 프레임 준비
    endpoints = output / "endpoints"
    endpoints.mkdir(exist_ok=True)

    copyfile(
        paths[0],
        endpoints / "frame_000.jpg"
    )

    copyfile(
        paths[end],
        endpoints / "frame_001.jpg"
    )

    check_path = output / "checkpoints.json"

    # 3. 독립 대응점 선택
    if not check_path.exists():

        select_checkpoints(
            folder=endpoints,
            filename=check_path
        )

    if not check_path.exists():
        print("Checkpoints not saved")
        return

    with open(check_path, encoding="utf-8") as f:
        checkpoints = json.load(f)

    check = np.asarray(
        checkpoints.get("0-1", []),
        dtype=np.float64
    )

    if check.shape != (5, 4):
        raise ValueError("Invalid E7 checkpoints")

    check1 = check[:, :2]
    check2 = check[:, 2:]

    # 4. SIFT 특징점 계산 및 재사용
    features = {}

    for i, path in paths.items():

        gray = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if gray is None:
            raise ValueError(f"Invalid frame: {i}")

        features[i] = sift_features(gray)

        print("Features:", i)

    rows = []
    pair_rows = []

    # 5. Frame Interval 변경
    for interval in [5, 15, 30, 60]:

        ids = list(range(0, end+1, interval))

        pair_h = []
        inlier_counts = []
        inlier_ratios = []

        failed_pairs = 0

        start = perf_counter()

        print("\nInterval:", interval)

        # 6. 인접 Homography 계산
        for a, b in zip(ids[:-1], ids[1:]):

            xy1, desc1 = features[a]
            xy2, desc2 = features[b]

            matches = match_descriptors(
                desc1, desc2, ratio=0.75
            )

            pts1 = xy1[matches[:, 0]]
            pts2 = xy2[matches[:, 1]]

            # 평가용 Checkpoint 주변 제외
            keep = np.ones(len(matches), dtype=bool)

            if a == 0:

                d = np.linalg.norm(
                    pts1[:, None, :]
                    - check1[None, :, :],
                    axis=2
                )

                keep &= d.min(axis=1) >= 5

            if b == end:

                d = np.linalg.norm(
                    pts2[:, None, :]
                    - check2[None, :, :],
                    axis=2
                )

                keep &= d.min(axis=1) >= 5

            pts1 = pts1[keep]
            pts2 = pts2[keep]

            row = {
                "interval": interval,
                "pair": f"{a}-{b}",
                "matches": len(pts1),
                "inliers": None,
                "inlier_ratio": None,
                "status": "failed"
            }

            try:

                H, mask = ransac_homography(
                    pts1, pts2,
                    iterations=500,
                    threshold=3.0,
                    normalize=True,
                    refit=True,
                    seed=0
                )

            except (ValueError,
                    np.linalg.LinAlgError) as e:

                failed_pairs += 1
                row["status"] = str(e)

            else:

                pair_h.append(H)

                n = int(mask.sum())
                w = float(mask.mean())

                inlier_counts.append(n)
                inlier_ratios.append(w)

                row.update({
                    "inliers": n,
                    "inlier_ratio": w,
                    "status": "success"
                })

            pair_rows.append(row)

            print(row)

        # 7. 전체 누적 Homography
        accumulated_error = None
        max_error = None
        point_errors = None

        status = "failed"

        if failed_pairs == 0:

            try:

                transforms = chain_homographies(
                    pair_h,
                    len(ids)-1
                )

                H_total = transforms[0]

                errors = reprojection_errors(
                    check1, check2, H_total
                )

                if not np.isfinite(errors).all():
                    raise ValueError(
                        "Invalid accumulated error"
                    )

            except (ValueError,
                    np.linalg.LinAlgError) as e:

                status = str(e)

            else:

                accumulated_error = float(
                    errors.mean()
                )

                max_error = float(errors.max())
                point_errors = errors.tolist()

                status = "success"

                # 8. 마지막 프레임 오차 시각화
                result = cv2.imread(
                    str(paths[end])
                )

                predicted = project_points(
                    check1, H_total
                )

                h, w = result.shape[:2]

                for k in range(5):

                    actual = tuple(
                        np.rint(check2[k]).astype(int)
                    )

                    x, y = predicted[k]

                    cv2.circle(
                        result, actual,
                        6, (0, 255, 0), 2
                    )

                    if 0 <= x < w and 0 <= y < h:

                        pred = (
                            int(round(x)),
                            int(round(y))
                        )

                        cv2.circle(
                            result, pred,
                            4, (0, 0, 255), -1
                        )

                        cv2.line(
                            result, actual, pred,
                            (0, 255, 255), 2
                        )

                    cv2.putText(
                        result,
                        f"{errors[k]:.2f}px",
                        (actual[0]+8, actual[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1
                    )

                cv2.imwrite(
                    str(output /
                        f"interval_{interval}.png"),
                    result
                )

        # 9. 간격별 요약 통계
        summary = {
            "interval": interval,
            "first_frame": 0,
            "last_frame": end,
            "num_frames": len(ids),
            "num_pairs": len(ids)-1,
            "failed_pairs": failed_pairs,

            "mean_inliers":
                float(np.mean(inlier_counts))
                if inlier_counts else None,

            "min_inliers":
                int(min(inlier_counts))
                if inlier_counts else None,

            "mean_inlier_ratio":
                float(np.mean(inlier_ratios))
                if inlier_ratios else None,

            "accumulated_error": accumulated_error,
            "max_error": max_error,
            "point_errors": point_errors,
            "runtime": perf_counter()-start,
            "status": status
        }

        rows.append(summary)

        print("\nSummary:", summary)

    # 10. 결과 저장
    for filename, data in [
        ("stats", rows),
        ("pair_stats", pair_rows)
    ]:

        with open(
            output / f"{filename}.json",
            "w", encoding="utf-8"
        ) as f:

            json.dump(data, f, indent=4)

        with open(
            output / f"{filename}.csv",
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=data[0].keys()
            )

            writer.writeheader()
            writer.writerows(data)

    print("\nE7 completed")
    print("Results saved:", output)

def measure_area_stretch(image, H):

    h, w = image.shape[:2]

    corners = np.array([
        [0, 0],
        [w-1, 0],
        [w-1, h-1],
        [0, h-1]
    ], dtype=np.float64)

    warped = project_points(corners, H)

    x = warped[:, 0]
    y = warped[:, 1]

    # Shoelace Formula
    area = 0.5 * abs(
        np.sum(
            x*np.roll(y, -1)
            - y*np.roll(x, -1)
        )
    )

    original_area = (w-1)*(h-1)

    return float(area / original_area)

def experiment_e8():

    output = Path("results/E8")
    output.mkdir(parents=True, exist_ok=True)

    # 1. 이미지 불러오기
    paths = sorted(
        Path("set1_frames").glob("frame_*.jpg")
    )

    images = [
        cv2.imread(str(p))
        for p in paths
    ]

    if len(images) < 3 or any(
        img is None for img in images
    ):
        raise ValueError("Check input images")

    # 2. Homography 계산
    pair_h, _ = estimate_pairwise_homographies(
        images,
        ratio=0.75,
        iterations=500,
        threshold=3.0,
        normalize=True,
        refit=True,
        seed=0
    )

    rows = []

    # 3. Reference Frame 변경
    for reference in ["first", "middle"]:

        print("\nReference:", reference)

        ref_index = (
            0 if reference == "first"
            else len(images)//2
        )

        transforms = chain_homographies(
            pair_h, ref_index
        )

        # 4. Canvas 크기 계산
        T, out_shape = compute_canvas(
            images, transforms
        )

        h = int(out_shape[0])
        w = int(out_shape[1])

        canvas_area = h*w

        # 5. 프레임별 면적 확대 비율
        stretches = [
            measure_area_stretch(image, H)
            for image, H
            in zip(images, transforms)
        ]

        row = {
            "reference": reference,
            "reference_index": ref_index,
            "num_frames": len(images),
            "canvas_height": h,
            "canvas_width": w,
            "canvas_area": canvas_area,
            "valid_pixels": None,
            "first_frame_stretch": stretches[0],
            "last_frame_stretch": stretches[-1],
            "max_stretch": max(stretches),
            "all_stretches": stretches,
            "runtime": None,
            "status": "failed"
        }

        # 6. 파노라마 생성
        start = perf_counter()

        try:

            panorama, mask, _ = stitch_panorama(
                images,
                pair_h,
                reference=reference,
                width=50
            )

        except (ValueError,
                np.linalg.LinAlgError) as e:

            row["status"] = str(e)

            if str(e) == "Canvas is too large":
                # Preserve original metrics; render only a scaled preview.
                scale = min(0.25, (2_000_000 / canvas_area)**0.5)
                S = np.diag([scale, scale, 1.0])
                small_shape = tuple(int(np.ceil((v-1)*scale))+1 for v in (h,w))
                preview = np.zeros(small_shape + images[0].shape[2:], dtype=images[0].dtype)
                preview_mask = np.zeros(small_shape, dtype=bool)
                for image, H in zip(images, transforms):
                    warped, valid = inverse_warping(image, S @ T @ H, small_shape, method="bilinear")
                    preview, preview_mask = alpha_blend(preview, warped, preview_mask, valid, width=50*scale)
                if not cv2.imwrite(str(output / f"panorama_{reference}_preview.png"), preview):
                    raise IOError("Preview saving failed")

        else:

            row.update({
                "valid_pixels": int(mask.sum()),
                "runtime": perf_counter()-start,
                "status": "success"
            })

            # 7. 결과 이미지 저장
            cv2.imwrite(
                str(output /
                    f"panorama_{reference}.png"),
                panorama
            )

        rows.append(row)

        print(row)

    # 8. JSON 저장
    with open(
        output / "stats.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(rows, f, indent=4)

    # 9. CSV 저장
    with open(
        output / "stats.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nE8 completed")
    print("Results saved:", output)

def experiment_e9():

    output = Path("results/E9")
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    pano_rows = []

    # 1. Set1과 Set2 비교
    for dataset in ["set1", "set2"]:

        paths = sorted(
            Path(f"{dataset}_frames").glob("frame_*.jpg")
        )

        images = [
            cv2.imread(str(p))
            for p in paths
        ]

        if len(images) < 2 or any(
            img is None for img in images
        ):
            raise ValueError(f"Check images: {dataset}")

        grays = [
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for img in images
        ]

        # 2. SIFT 특징점 검출
        features = [
            sift_features(gray)
            for gray in grays
        ]

        pair_h = []

        print("\nDataset:", dataset)

        # 3. 인접 프레임 Matching
        for i in range(len(images)-1):

            xy1, desc1 = features[i]
            xy2, desc2 = features[i+1]

            matches = match_descriptors(
                desc1, desc2, ratio=0.75
            )

            pts1 = xy1[matches[:, 0]]
            pts2 = xy2[matches[:, 1]]

            row = {
                "dataset": dataset,
                "pair": f"{i}-{i+1}",
                "matches": len(matches),
                "inliers": None,
                "outliers": None,
                "inlier_ratio": None,
                "mean_inlier_error": None,
                "status": "failed"
            }

            # 4. Homography 계산
            try:

                H, mask = ransac_homography(
                    pts1, pts2,
                    iterations=500,
                    threshold=3.0,
                    normalize=True,
                    refit=True,
                    seed=0
                )

            except (ValueError,
                    np.linalg.LinAlgError) as e:

                row["status"] = str(e)

            else:

                pair_h.append(H)

                errors = reprojection_errors(
                    pts1, pts2, H
                )

                row.update({
                    "inliers": int(mask.sum()),
                    "outliers": int((~mask).sum()),
                    "inlier_ratio": float(mask.mean()),
                    "mean_inlier_error":
                        float(errors[mask].mean()),
                    "status": "success"
                })

                # Matching 결과 저장
                save_matching_image(
                    grays[i], grays[i+1],
                    xy1, xy2, matches, mask,
                    output / f"{dataset}_{i}-{i+1}_matches.jpg"
                )

            rows.append(row)

            print(row)

        # 5. 파노라마 생성
        pano_row = {
            "dataset": dataset,
            "num_frames": len(images),
            "canvas_height": None,
            "canvas_width": None,
            "valid_pixels": None,
            "status": "failed"
        }

        if len(pair_h) == len(images)-1:

            try:

                panorama, mask, _ = stitch_panorama(
                    images,
                    pair_h,
                    reference="middle",
                    width=50
                )

            except (ValueError,
                    np.linalg.LinAlgError) as e:

                pano_row["status"] = str(e)

            else:

                pano_row.update({
                    "canvas_height":
                        int(panorama.shape[0]),
                    "canvas_width":
                        int(panorama.shape[1]),
                    "valid_pixels": int(mask.sum()),
                    "status": "success"
                })

                cv2.imwrite(
                    str(output / f"panorama_{dataset}.png"),
                    panorama
                )

                # Set2의 Ghosting 확인용 이미지
                if dataset == "set2":

                    overlay, _, _ = stitch_panorama(
                        images,
                        pair_h,
                        reference="middle",
                        width=None
                    )

                    cv2.imwrite(
                        str(output / "set2_whole_overlap.png"),
                        overlay
                    )

        else:

            pano_row["status"] = "Pairwise estimation failed"

        pano_rows.append(pano_row)

        print("Panorama:", pano_row)

    # 6. JSON 및 CSV 저장
    for filename, data in [
        ("stats", rows),
        ("panorama_stats", pano_rows)
    ]:

        with open(
            output / f"{filename}.json",
            "w", encoding="utf-8"
        ) as f:

            json.dump(data, f, indent=4)

        with open(
            output / f"{filename}.csv",
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=data[0].keys()
            )

            writer.writeheader()
            writer.writerows(data)

    print("\nE9 completed")
    print("Results saved:", output)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--e4-summary", action="store_true")

    parser.add_argument(
        "--e1a", action="store_true"
    )

    parser.add_argument(
        "--e1b", action="store_true"
    )

    parser.add_argument(
        "--e1b-baseline", action="store_true"
    )

    parser.add_argument(
        "--e2", action="store_true"
    )

    parser.add_argument(
    "--e3", action="store_true"
    )

    parser.add_argument(
    "--e4", action="store_true"
    )

    parser.add_argument(
    "--e5", action="store_true"
    )

    parser.add_argument(
    "--e6", action="store_true"
    )

    parser.add_argument(
    "--e7", action="store_true"
    )

    parser.add_argument(
    "--e8", action="store_true"
    )

    parser.add_argument(
    "--e9", action="store_true"
    )


    args = parser.parse_args()

    if args.e1a:
        experiment_e1a()

    elif args.e1b:
        experiment_e1b()

    elif args.e1b_baseline:
        experiment_e1b(baseline_only=True)

    elif args.e2:
        experiment_e2()

    elif args.e3:
        experiment_e3()

    elif args.e4:
        experiment_e4()

    elif args.e4_summary:
        summarize_e4_inliers()

    elif args.e5:
        experiment_e5() 

    elif args.e6:
        experiment_e6()  

    elif args.e7:
        experiment_e7()

    elif args.e8:
        experiment_e8()

    elif args.e9:
        experiment_e9()
        
    else:
        parser.print_help()