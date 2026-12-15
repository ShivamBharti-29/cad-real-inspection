import json
import cv2
import numpy as np


def extract_stencil_map(mask_img: np.ndarray) -> np.ndarray:
    """
    Finds the channel in Mask_00_00.bmp that stores the integer StencilValues (1..32).
    """
    if len(mask_img.shape) == 2:
        return mask_img

    # Check each channel (B=0, G=1, R=2) for non-zero values matching small stencil IDs
    for ch in [2, 0, 1]:  # Red first (common in Unreal/Blender stencil exports), then Blue, Green
        channel_data = mask_img[:, :, ch]
        if np.any((channel_data > 0) & (channel_data <= 100)):
            return channel_data

    # Fallback: use max across BGR channels
    return np.max(mask_img[:, :, :3], axis=2)


def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Returns only the biggest connected blob of a binary (0/255) mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if n <= 1:
        return binary_mask
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == best) * 255).astype(np.uint8)


def load_part_masks(json_path: str, mask_path: str, min_pixel_area: int = 1500):
    with open(json_path, "r") as f:
        data = json.load(f)

    root_key = list(data.keys())[0]
    part_entries = data[root_key]

    mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask_img is None:
        raise FileNotFoundError(f"Could not load mask image at: {mask_path}")

    stencil_map = extract_stencil_map(mask_img)

    visible_parts = []
    for entry in part_entries:
        name = entry["Name"]
        stencil_val = int(entry["StencilValue"])

        binary_mask = (stencil_map == stencil_val).astype(np.uint8) * 255
        pixel_count = cv2.countNonZero(binary_mask)

        # Ignore parts occluded behind the box in this camera angle.
        # An occluded part can leave scattered stray pixels in the stencil, so the
        # decision uses the largest connected blob, not the total pixel count.
        core_mask = _largest_component(binary_mask)
        if cv2.countNonZero(core_mask) < min_pixel_area:
            continue

        x, y, w, h = cv2.boundingRect(binary_mask)
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        visible_parts.append(
            {
                "name": name,
                "stencil_value": stencil_val,
                "mask": binary_mask,
                "core_mask": core_mask,
                "bbox": (x, y, w, h),
                "area": pixel_count,
                "contours": contours,
            }
        )

    return visible_parts, stencil_map.shape[:2]


if __name__ == "__main__":
    parts, shape = load_part_masks("data/case1/0000.json", "data/case1/Mask_00_00.bmp")
    print(f"Mask Resolution: {shape} | Visible Parts Found: {len(parts)}")
    for p in parts:
        print(f"  [{p['stencil_value']:02d}] {p['name']:35s} -> area: {p['area']} px")