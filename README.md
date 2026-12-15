# CAD-to-Real Visual & Dimensional Part Inspection System

An end-to-end computer vision pipeline that verifies whether physical assemblies match their digital CAD models—solving **Part Presence/Absence Detection** (working Python implementation) and **Spatial Location & Dimensional Metrology** (scalable system architecture) within one unified framework.

---

## 1. Unified System Architecture

Both problem statements share a common **CAD Mask Parsing & Cross-Domain Registration** backbone:

```text
[Stage 1: CAD & Stencil Mask Ingestion]
   0000.json + Mask_00_00.bmp + FG_00.png
          │  • Extract per-part binary masks via StencilValue (Red channel)
          │  • Filter occluded/non-visible parts by minimum visible pixel area
          ▼
[Stage 2: Cross-Domain Image Alignment]
   Real Inspection Image (BG_00_TestImage*.png)
          │  • Resolution normalization + ORB/RANSAC homography safeguard
          ▼
[Stage 3: Part Presence / Absence Engine]  ◄── PROBLEM STATEMENT 1 (Working Code)
   • Illumination-normalized Sobel gradient magnitude (CLAHE + Sobel)
   • Edge energy & strong-edge density ratio per part mask
   • Outputs:
       1. Side-by-side CAD & Real visual overlay (Green = Present, Red = Absent)
       2. Structured JSON inspection report with confidence scores
          │
          ▼  (Filter to parts classified as "Present")
[Stage 4: Fine-Grained Instance Segmentation & 6-DoF Pose]  ◄── PROBLEM STATEMENT 2
   • 2D Prompted Segmentation: Pass CAD bounding box & centroid into SAM 2
     to extract the physical part's exact contour (C_real) and mask (M_real)
   • 3D Pose Upgrade (when .STEP/.STL CAD mesh is available):
     FoundationPose / PnP solver for full 6-DoF translation (t) & rotation (R)
          │
          ▼
[Stage 5: Spatial Location & Dimensional Metrology]  ◄── PROBLEM STATEMENT 2
   • Pixel-to-mm calibration via camera intrinsics (K, working distance Z) or chassis fiducials
   • Location checks: Centroid offset (Δd), orientation error (Δθ), and mask IoU
   • Dimension checks: Minimum-area bounding box (ΔW, ΔH) & caliper tolerances
   • Output: Pass / Out-of-Tolerance Engineering Report

---

## 2. How to Run (Problem Statement 1)

```bash
pip install -r requirements.txt

# Case 1: CAD vs the three test images
python main.py --json data/case1/0000.json --mask data/case1/Mask_00_00.bmp --cad data/case1/FG_00.png --real data/case1/BG_00_TestImage.png  --out outputs/case1
python main.py --json data/case1/0000.json --mask data/case1/Mask_00_00.bmp --cad data/case1/FG_00.png --real data/case1/BG_00_TestImage2.png --out outputs/case1
python main.py --json data/case1/0000.json --mask data/case1/Mask_00_00.bmp --cad data/case1/FG_00.png --real data/case1/BG_00_TestImage3.png --out outputs/case1

# Case 2: CAD vs the original real photo
python main.py --json data/case2/0000.json --mask data/case2/Mask_00_00.bmp --cad data/case2/FG_00.png --real data/case2/BG_00.png --out outputs/case2
```

Each run saves two files in `--out`:
- `<name>_inspection.png` - CAD (left) and real image (right), **Green = Present, Red = Absent** (saved at about 3200 px wide).
- `<name>_report.json` - per-part status, confidence score, bounding box and the reason for the decision.

## 3. How Presence / Absence Is Decided

1. **Visible parts only.** A part is judged only if its largest connected blob in the stencil mask is at least 1500 px. Parts hidden in this camera view leave only scattered stray pixels, so they are skipped and not reported as "Absent".
2. **Edge-score check.** Edge energy and strong-edge density (CLAHE + Sobel) inside the part's mask are compared between the CAD render and the real image.
3. **Flat-region check (fasteners).** An empty bolt hole has strong rim edges but is flat and the same colour as the surface around it. A fastener that passed step 2 is marked Absent if its region has very low texture and almost no colour contrast with its surroundings (`reason: flat-region-blends-into-surface` in the JSON).

## 4. Results & Limitations

| Image | Result |
|-------|--------|
| `BG_00_TestImage` | Erased top-right bolt and washer correctly marked **Absent** |
| `BG_00_TestImage2` | Bolt with a smudge nearby is still there, so all parts **Present** |
| `BG_00_TestImage3` | Scribbled top-left washer/bolt correctly marked **Absent** |
| `BG_00` (original photo, Case 2) | The two empty top plate bolt holes are marked **Absent**; the two bottom plate bolts and the side bolts are **Present** |

**Limitations**
- Thresholds are set by hand on this one part and view, so they may need retuning for other parts, lighting or camera angles.
- Alignment uses a simple ORB/RANSAC homography on a same-size image; large viewpoint changes need proper pose estimation (see Problem Statement 2 above).
- Very small or occluded parts are reported as not visible and are not judged.
- A fastener that is present but covered or painted over to look flat could be marked Absent.
