# Oil Spill SAR Image Dataset Documentation

## Overview
This document describes the structure, annotations, and processing pipeline for the Oil Spill Detection dataset used in this project. The dataset consists of Synthetic Aperture Radar (SAR) imagery, designed to train an AI model (such as YOLOv8-seg) for instance segmentation of oil spills on water surfaces.

## Dataset Structure
The dataset follows the standard YOLO configuration structure organized into `images` and `labels` directories, further split into `train` and `val` sets.

### Directory Layout
```text
dataset/
├── images/
│   ├── train/      # Contains ~4857 SAR images (.jpg, .png, .tif, etc.)
│   └── val/        # Contains ~8 validation images
└── labels/
    ├── train/      # Auto-generated YOLO segmentation labels (.txt)
    └── val/        # Auto-generated YOLO segmentation labels (.txt)
```

### Configuration (`data.yaml`)
- **Path:** `dataset`
- **Training Set:** `images/train`
- **Validation Set:** `images/val`
- **Classes:** 
  - `0`: `oil`

## Annotation Methodology (`labelling.py`)
Since manual polygon annotation is time-consuming, the annotations for this dataset were generated automatically using a traditional computer vision pipelined programmed in `labelling.py`. The script processes raw SAR imagery to extract polygon approximations of oil spill regions and writes them into YOLO format.

### Auto-Labeling Pipeline
1. **Preprocessing & Filtering:**
   - **Contrast Enhancement:** `cv2.equalizeHist()` maximizes the intensity variance.
   - **Noise Reduction:** A `9x9` Gaussian Blur is applied to reduce the characteristic "salt-and-pepper" speckle noise commonly found in SAR imagery.
2. **Thresholding:** 
   - `cv2.adaptiveThreshold` extracts darker spill regions against the brighter water background.
3. **Morphological Operations:**
   - A sequence of opening (2 iterations) and closing (3 iterations) using a `7x7` elliptical kernel cleans up minor artifacts and merges fragmented spill blobs.
4. **Contour Extraction & Polygon Approximation:**
   - Contours are generated and filtered by an area threshold (`> 300` pixels) to remove erroneous noise.
   - Polygons are simplified using the Douglas-Peucker algorithm (`cv2.approxPolyDP`) and scaled to normalized continuous bounding coordinates `(x, y) ∈ [0, 1]`.

### Negative Samples handling
The labeling pipeline incorporates explicit handling for background/negative images. If the source image filename contains `cls_0`, the script assumes it lacks oil spills entirely. Empty `.txt` files are generated accordingly, establishing critical "negative samples" to teach the YOLO model to reduce false-positive detections.

## Best Practices & Future Work
- **Class Imbalance / Validation Split:** The current `val` split contains only 8 images while `train` contains thousands. It is highly recommended to partition more data (e.g., 10-20%) into the validation set for proper evaluation of generalization.
- **Human Verification:** Because the labeling process is fully automated and relies heavily on thresholding/blurring tuning, it is advisable to manually review a random subset of the generated labels inside `labels/train` using an annotation tool (e.g., CVAT or Roboflow) to ensure contours capture spill boundaries exactly.
