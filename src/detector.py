import cv2
import numpy as np


def compute_edge_gradient_map(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    blurred = cv2.GaussianBlur(norm, (3, 3), 0)

    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(grad_x, grad_y)


def align_real_to_cad(cad_img: np.ndarray, real_img: np.ndarray) -> np.ndarray:
    h_cad, w_cad = cad_img.shape[:2]
    if real_img.shape[:2] != (h_cad, w_cad):
        real_img = cv2.resize(real_img, (w_cad, h_cad), interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(3000)
    kp1, des1 = orb.detectAndCompute(cad_img, None)
    kp2, des2 = orb.detectAndCompute(real_img, None)

    if des1 is None or des2 is None or len(kp1) < 20 or len(kp2) < 20:
        return real_img

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)[:150]

    if len(matches) < 15:
        return real_img

    src_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is not None and np.linalg.norm(H - np.eye(3)) < 15.0:
        return cv2.warpPerspective(real_img, H, (w_cad, h_cad))

    return real_img


def blends_into_surface(real_lab, core_mask, other_parts_mask, max_contrast=8.0, max_texture=6.0):
    """
    Secondary cue for a missing fastener: where a bolt/nut/washer should be, the real image
    shows a flat patch (almost no texture) whose colour matches the surface around it,
    e.g. an empty hole or a repainted area. Returns (blends_in, contrast, texture).
    A real fastener is either textured (logo, thread, edges) or clearly different in colour.
    """
    inner = cv2.erode(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
    if cv2.countNonZero(inner) < 50:
        inner = core_mask
    r = max(8, int(np.sqrt(cv2.countNonZero(core_mask)) * 0.35))
    outer = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    gap = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(gap))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(other_parts_mask))
    if cv2.countNonZero(ring) < 50:
        return False, None, None

    contrast = float(np.linalg.norm(real_lab[inner > 0].mean(0) - real_lab[ring > 0].mean(0)))
    texture = float(real_lab[inner > 0].std(0).mean())
    return (contrast < max_contrast and texture < max_texture), round(contrast, 2), round(texture, 2)


def detect_parts_presence(
    cad_img: np.ndarray,
    real_img: np.ndarray,
    visible_parts: list,
    fastener_threshold: float = 0.45,
    panel_threshold: float = 0.35,
):
    real_aligned = align_real_to_cad(cad_img, real_img)
    cad_grad = compute_edge_gradient_map(cad_img)
    real_grad = compute_edge_gradient_map(real_aligned)

    real_lab = cv2.cvtColor(real_aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    small_parts_mask = np.zeros(real_aligned.shape[:2], np.uint8)
    for p in visible_parts:
        if p["area"] <= 50000:
            small_parts_mask |= p.get("core_mask", p["mask"])

    results = []
    for part in visible_parts:
        mask_bool = part["mask"] > 0

        cad_energy = float(np.mean(cad_grad[mask_bool]))
        real_energy = float(np.mean(real_grad[mask_bool]))
        ratio = real_energy / (cad_energy + 1e-5)

        cad_strong_edges = np.mean(cad_grad[mask_bool] > 40.0)
        real_strong_edges = np.mean(real_grad[mask_bool] > 40.0)
        density_ratio = real_strong_edges / (cad_strong_edges + 1e-5)

        combined_score = 0.5 * min(ratio, 1.5) + 0.5 * min(density_ratio, 1.5)

        # Large panels (>50,000 px) have fewer interior edges than bolts/washers
        threshold = panel_threshold if part["area"] > 50000 else fastener_threshold
        is_present = combined_score >= threshold
        reason = "edge-score"

        # Second opinion for fasteners that the edge score accepted: an empty hole has
        # strong rim edges but is flat and blends into the surface around it.
        contrast = texture = None
        if part["area"] <= 50000:
            core = part.get("core_mask", part["mask"])
            others = cv2.bitwise_and(small_parts_mask, cv2.bitwise_not(core))
            blends, contrast, texture = blends_into_surface(real_lab, core, others)
            if is_present and blends:
                is_present = False
                reason = "flat-region-blends-into-surface"

        results.append(
            {
                **part,
                "present": bool(is_present),
                "confidence_score": round(float(combined_score), 3),
                "real_edge_energy": round(real_energy, 2),
                "cad_edge_energy": round(cad_energy, 2),
                "surround_contrast": contrast,
                "texture_std": texture,
                "reason": reason,
            }
        )

    return results, real_aligned