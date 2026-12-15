import argparse
import json
import os
import cv2
from src.mask_parser import load_part_masks
from src.detector import detect_parts_presence
from src.visualizer import render_comparison


def run_inspection(json_path: str, mask_path: str, cad_path: str, real_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    cad_img = cv2.imread(cad_path)
    real_img = cv2.imread(real_path)
    if cad_img is None or real_img is None:
        raise FileNotFoundError(f"Could not read CAD ({cad_path}) or Real ({real_path}) image.")

    visible_parts, _ = load_part_masks(json_path, mask_path)
    results, real_aligned = detect_parts_presence(cad_img, real_img, visible_parts)

    base_name = os.path.splitext(os.path.basename(real_path))[0]
    out_img_path = os.path.join(out_dir, f"{base_name}_inspection.png")
    out_json_path = os.path.join(out_dir, f"{base_name}_report.json")

    render_comparison(cad_img, real_aligned, results, out_img_path)

    report = [
        {
            "part_name": r["name"],
            "stencil_value": r["stencil_value"],
            "status": "Present" if r["present"] else "Absent",
            "confidence_score": r["confidence_score"],
            "bbox": r["bbox"],
            "reason": r.get("reason", "edge-score"),
        }
        for r in results
    ]
    with open(out_json_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Inspection Complete: {base_name} ===")
    for item in report:
        print(f"  {item['part_name']:38s} -> {item['status']:8s} (score: {item['confidence_score']})")
    print(f"\nSaved visual output to: {out_img_path}")
    print(f"Saved JSON report to:   {out_json_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAD-to-Real Part Presence Inspection")
    parser.add_argument("--json", required=True, help="Path to 0000.json")
    parser.add_argument("--mask", required=True, help="Path to Mask_00_00.bmp")
    parser.add_argument("--cad", required=True, help="Path to FG_00.png")
    parser.add_argument("--real", required=True, help="Path to real test image")
    parser.add_argument("--out", default="outputs", help="Output directory")
    args = parser.parse_args()

    run_inspection(args.json, args.mask, args.cad, args.real, args.out)