import cv2
import numpy as np
import csv
import os

IMG_DIR = "test_images"
OUT_DIR = "annotated_output"
os.makedirs(OUT_DIR, exist_ok=True)

# STRICTER HSV thresholds — require higher saturation
# (saturation 150+ instead of 120+, value 130+ instead of 100+)
LOWER_RED_1 = np.array([0, 150, 130])
UPPER_RED_1 = np.array([8, 255, 255])
LOWER_RED_2 = np.array([165, 150, 130])
UPPER_RED_2 = np.array([179, 255, 255])

# STRICTER area threshold — require 400 pixels (was 200)
# This is roughly equivalent to a LED that's at least ~22 pixels wide
MIN_AREA = 400


def detect_red(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, LOWER_RED_1, UPPER_RED_1)
    mask2 = cv2.inRange(hsv, LOWER_RED_2, UPPER_RED_2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Smaller morphological kernel — less aggressive cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area >= MIN_AREA and area > best_area:
            best = c
            best_area = area

    if best is None:
        return False, None, mask

    x, y, w, h = cv2.boundingRect(best)
    return True, (x, y, w, h, int(best_area)), mask


def annotate(img, detected, bbox):
    out = img.copy()
    if detected:
        x, y, w, h, area = bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = "RED DETECTED (area=" + str(area) + "px)"
        cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(out, "no red", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    return out


def load_ground_truth():
    gt = {}
    with open("ground_truth.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[row["filename"]] = row["true_label"]
    return gt


def classify_result(detected, true_label):
    if true_label == "red" and detected:
        return "TP"
    if true_label == "red" and not detected:
        return "FN"
    if true_label != "red" and detected:
        return "FP"
    if true_label != "red" and not detected:
        return "TN"


def main():
    gt = load_ground_truth()
    results = []
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}

    for fname in sorted(gt.keys()):
        path = os.path.join(IMG_DIR, fname)
        img = cv2.imread(path)
        if img is None:
            print("WARNING: could not read", path)
            continue

        detected, bbox, _ = detect_red(img)
        true_label = gt[fname]
        result = classify_result(detected, true_label)
        counts[result] += 1

        annotated = annotate(img, detected, bbox)
        cv2.imwrite(os.path.join(OUT_DIR, fname), annotated)

        results.append({
            "filename": fname,
            "true_label": true_label,
            "detected": "red" if detected else "no_red",
            "area_px": bbox[4] if bbox else 0,
            "result": result,
        })

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "true_label", "detected", "area_px", "result"])
        writer.writeheader()
        writer.writerows(results)

    total = sum(counts.values())
    accuracy = (counts["TP"] + counts["TN"]) / total if total else 0
    precision = counts["TP"] / (counts["TP"] + counts["FP"]) if (counts["TP"] + counts["FP"]) else 0
    recall = counts["TP"] / (counts["TP"] + counts["FN"]) if (counts["TP"] + counts["FN"]) else 0

    print("")
    print("=" * 50)
    print("F1.1 OpenCV detector - test results")
    print("=" * 50)
    print("Test images processed:    " + str(total))
    print("True positives  (TP):     " + str(counts['TP']) + "  (red correctly detected)")
    print("True negatives  (TN):     " + str(counts['TN']) + "  (non-red correctly ignored)")
    print("False positives (FP):     " + str(counts['FP']) + "  (non-red flagged as red)")
    print("False negatives (FN):     " + str(counts['FN']) + "  (red missed)")
    print("-" * 50)
    print("Overall accuracy:         {:.1%}".format(accuracy))
    print("Precision (TP / TP+FP):   {:.1%}".format(precision))
    print("Recall    (TP / TP+FN):   {:.1%}".format(recall))
    print("=" * 50)
    print("Annotated images saved to: " + OUT_DIR + "/")
    print("Detailed results saved to: results.csv")


if __name__ == "__main__":
    main()
