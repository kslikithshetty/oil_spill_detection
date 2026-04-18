import cv2
import os

image_folder = "dataset/images/train"
label_folder = "dataset/labels/train"

# pick one image
img_name = os.listdir(image_folder)[0]

img_path = os.path.join(image_folder, img_name)
label_path = os.path.join(label_folder, img_name.replace(".jpg", ".txt"))

img = cv2.imread(img_path)
h, w, _ = img.shape

# check if label exists
if os.path.exists(label_path):

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        data = list(map(float, line.strip().split()))
        cls = int(data[0])
        coords = data[1:]

        # reconstruct polygon points
        import numpy as np
        points = []
        for i in range(0, len(coords), 2):
            if i + 1 < len(coords):
                px = int(coords[i] * w)
                py = int(coords[i+1] * h)
                points.append([px, py])

        if len(points) >= 3:
            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            # draw polygon
            cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

# save image
output_path = "visual_check.jpg"
cv2.imwrite(output_path, img)
print(f"Saved labeled image to {output_path}")