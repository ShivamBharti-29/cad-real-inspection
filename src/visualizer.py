import cv2
import numpy as np


def render_comparison(
    cad_img: np.ndarray,
    real_img: np.ndarray,
    results: list,
    output_path: str,
    skip_background_box: bool = True,
    max_width: int = 3200,
):
    """
    Highlights Present parts in GREEN and Absent parts in RED on both
    the CAD reference image and the Real inspection image.
    """
    # Text and line sizes scale with the image so labels stay readable after the
    # final downscale (a 4032 px photo is saved as a ~3200 px wide comparison image).
    panel_w = cad_img.shape[1]
    k = max(1.0, panel_w / 1600.0)
    line_w = max(2, int(round(2 * k)))
    cad_vis = cad_img.copy()
    real_vis = real_img.copy()
    cad_overlay = cad_vis.copy()
    real_overlay = real_vis.copy()

    for item in results:
        name = item["name"]
        # Skip coloring the entire outer chassis box so individual fasteners stand out clearly
        if skip_background_box and name.lower() == "box":
            continue

        color = (0, 220, 0) if item["present"] else (0, 0, 255)  # BGR: Green vs Red
        status_tag = "PRESENT" if item["present"] else "ABSENT"
        mask_bool = item["mask"] > 0

        cad_overlay[mask_bool] = color
        real_overlay[mask_bool] = color

        # Draw crisp contour borders on both images
        cv2.drawContours(cad_vis, item["contours"], -1, color, line_w)
        cv2.drawContours(real_vis, item["contours"], -1, color, line_w)

        # Add readable part status labels on the Real image
        x, y, w, h = item["bbox"]
        label = f"{name} [{status_tag}]"
        cv2.putText(
            real_vis,
            label,
            (max(x - 10, 10), max(y - 8, int(25 * k))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62 * k,
            color,
            line_w,
            cv2.LINE_AA,
        )

    # Blend translucent mask fill (35% overlay, 65% original image)
    cad_out = cv2.addWeighted(cad_overlay, 0.35, cad_vis, 0.65, 0)
    real_out = cv2.addWeighted(real_overlay, 0.35, real_vis, 0.65, 0)

    # Top banners
    cv2.putText(
        cad_out,
        "CAD REFERENCE (Green=Present, Red=Absent)",
        (int(30 * k), int(50 * k)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1 * k,
        (255, 255, 255),
        max(3, int(round(3 * k))),
    )
    cv2.putText(
        real_out,
        "REAL INSPECTION (Green=Present, Red=Absent)",
        (int(30 * k), int(50 * k)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1 * k,
        (255, 255, 255),
        max(3, int(round(3 * k))),
    )

    combined = np.hstack([cad_out, real_out])
    if combined.shape[1] > max_width:
        scale = max_width / combined.shape[1]
        combined = cv2.resize(
            combined,
            (max_width, int(round(combined.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(output_path, combined)
    return combined