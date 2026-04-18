import cv2
import os

image_folder = r"D:\oilspill_dataset\dataset\images"

# Collect all image files recursively from subdirectories
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

image_paths = []
for root, dirs, files in os.walk(image_folder):
    for fname in files:
        if fname.lower().endswith(image_extensions):
            image_paths.append((root, fname))

print(f"Found {len(image_paths)} images")

for root, img_name in image_paths:
    img_path = os.path.join(root, img_name)

    img = cv2.imread(img_path, 0)

    if img is None:
        print("Image not loaded:", img_path)
        continue

    # Enhance contrast
    img = cv2.equalizeHist(img)

    # Gaussian Blur to remove salt-and-pepper noise common in SAR
    blurred = cv2.GaussianBlur(img, (9, 9), 0)

    # Adaptive threshold (better for SAR)
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        15, 5
    )

    # Morphological operations to clean up small noise & merge blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = img.shape
    labels = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Increase min area to bypass noise
        if area > 300:
            # Simplify polygon to reduce the number of points
            epsilon = 0.01 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            # YOLO Segmentation requires at least 3 points (a polygon)
            if len(approx) >= 3:
                norm_coords = []
                for point in approx:
                    px, py = point[0]
                    norm_x = max(0.0, min(1.0, px / w))
                    norm_y = max(0.0, min(1.0, py / h))
                    norm_coords.append(f"{norm_x:.6f} {norm_y:.6f}")
                
                labels.append("0 " + " ".join(norm_coords))

    # If it is a class 0 background image, it should have no targets.
    # We clear any noise contours to provide correct empty negative samples to YOLO.
    if "cls_0" in img_name:
        labels = []

    # Use stem of filename only (no extension) for the label file
    stem = os.path.splitext(img_name)[0]
    
    # Determine proper label directory to respect train/val split
    label_dir = root.replace("images", "labels")
    os.makedirs(label_dir, exist_ok=True)
    
    label_file = os.path.join(label_dir, stem + ".txt")

    with open(label_file, "w") as f:
        for line in labels:
            f.write(line + "\n")

    print(f"{img_name}: {len(labels)} polygons")

print("Auto labeling done!")