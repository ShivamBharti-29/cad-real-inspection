import cv2
import numpy as np


def render_comparison(
    cad_img: np.ndarray,
    real_img: np.ndarray,
    results: list,
    output_path: str,
    skip_background_box: bool = True,
):
    """
    Highlights Present parts in GREEN and Absent parts in RED on both
    the CAD reference image and the Real inspection image.
    """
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
        cv2.drawContours(cad_vis, item["contours"], -1, color, 2)
        cv2.drawContours(real_vis, item["contours"], -1, color, 2)

        # Add readable part status labels on the Real image
        x, y, w, h = item["bbox"]
        label = f"{name} [{status_tag}]"
        cv2.putText(
            real_vis,
            label,
            (max(x - 10, 10), max(y - 8, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    # Blend translucent mask fill (35% overlay, 65% original image)
    cad_out = cv2.addWeighted(cad_overlay, 0.35, cad_vis, 0.65, 0)
    real_out = cv2.addWeighted(real_overlay, 0.35, real_vis, 0.65, 0)

    # Top banners
    cv2.putText(
        cad_out,
        "CAD REFERENCE (Green=Present, Red=Absent)",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3,
    )
    cv2.putText(
        real_out,
        "REAL INSPECTION (Green=Present, Red=Absent)",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3,
    )

    combined = np.hstack([cad_out, real_out])
    cv2.imwrite(output_path, combined)
    return combined