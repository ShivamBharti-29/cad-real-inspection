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