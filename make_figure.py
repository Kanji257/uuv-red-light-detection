import cv2
import numpy as np
import os

IMG_DIR = "annotated_output"
OUT_FILE = "figure_1_composite.png"

img_success = cv2.imread(os.path.join(IMG_DIR, "img_07_red_med.jpg"))
img_failure = cv2.imread(os.path.join(IMG_DIR, "img_14_red_hard.jpg"))

if img_success is None or img_failure is None:
    print("ERROR: could not load images")
    exit(1)

h, w = img_success.shape[:2]
PADDING = 20
GAP = 30
LABEL_HEIGHT = 60

canvas_w = PADDING + w + GAP + w + PADDING
canvas_h = PADDING + h + LABEL_HEIGHT + PADDING
canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

x1 = PADDING
y1 = PADDING
canvas[y1:y1+h, x1:x1+w] = img_success

x2 = PADDING + w + GAP
y2 = PADDING
canvas[y2:y2+h, x2:x2+w] = img_failure

font = cv2.FONT_HERSHEY_SIMPLEX
label_y = PADDING + h + 28

cv2.putText(canvas, "(a) Success - medium turbidity", (x1 + 10, label_y), font, 0.7, (0, 130, 0), 2)
cv2.putText(canvas, "True positive, 1542 px detected", (x1 + 10, label_y + 22), font, 0.55, (0, 0, 0), 1)

cv2.putText(canvas, "(b) Failure - heavy turbidity, small target", (x2 + 10, label_y), font, 0.7, (0, 0, 150), 2)
cv2.putText(canvas, "False negative, 0 px detected", (x2 + 10, label_y + 22), font, 0.55, (0, 0, 0), 1)

cv2.imwrite(OUT_FILE, canvas)
print("Composite figure saved to", OUT_FILE)
print("Dimensions: {}x{} px".format(canvas_w, canvas_h))
