import cv2
import numpy as np
import csv
import os
import random

random.seed(42)
np.random.seed(42)

OUT_DIR = "test_images"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_W, IMG_H = 640, 480

ground_truth = []


def make_underwater_background(difficulty="easy"):
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)

    if difficulty == "easy":
        img[:, :, 0] = 70
        img[:, :, 1] = 40
        img[:, :, 2] = 20
        noise_sigma = 8
        gradient_strength = 0
    elif difficulty == "medium":
        img[:, :, 0] = 90
        img[:, :, 1] = 60
        img[:, :, 2] = 25
        noise_sigma = 15
        gradient_strength = 30
    else:
        img[:, :, 0] = 110
        img[:, :, 1] = 80
        img[:, :, 2] = 35
        noise_sigma = 25
        gradient_strength = 60

    noise = np.random.normal(0, noise_sigma, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if gradient_strength > 0:
        gradient = np.tile(
            np.linspace(gradient_strength, 0, IMG_H, dtype=np.int16).reshape(-1, 1),
            (1, IMG_W)
        )
        for ch in range(3):
            img[:, :, ch] = np.clip(
                img[:, :, ch].astype(np.int16) + gradient, 0, 255
            ).astype(np.uint8)

    return img


def colour_for(name, brightness):
    b = int(min(255, max(0, brightness)))
    if name == "red":
        return (0, 0, b)
    elif name == "green":
        return (0, b, 0)
    elif name == "amber":
        return (0, int(b * 0.4), b)
    else:
        return (b, b, b)


def draw_light(img, colour, radius, position, brightness=255, water_cast=False, occlusion=False):
    cx, cy = position

    overlay = img.copy()
    cv2.circle(overlay, (cx, cy), radius + 8, colour_for(colour, brightness * 0.3), -1)
    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

    cv2.circle(img, (cx, cy), radius, colour_for(colour, brightness), -1)
    cv2.circle(img, (cx, cy), max(2, radius // 3), colour_for(colour, min(255, brightness + 30)), -1)

    if water_cast:
        cast = np.zeros_like(img)
        cast[:, :, 0] = 20
        img = cv2.addWeighted(img, 0.85, cast, 0.15, 0)

    if occlusion:
        ox = cx + random.randint(-radius, radius // 2)
        oy = cy + random.randint(-radius, radius // 2)
        cv2.circle(img, (ox, oy), max(4, radius // 2), (20, 20, 20), -1)

    return img


def generate_set():
    idx = 0

    for colour, label in [("red", "red"), ("red", "red"), ("green", "green"), ("green", "green"), (None, "none"), (None, "none")]:
        img = make_underwater_background("easy")
        if colour:
            radius = random.randint(20, 35)
            pos = (random.randint(80, IMG_W - 80), random.randint(80, IMG_H - 80))
            brightness = random.randint(200, 255)
            img = draw_light(img, colour, radius, pos, brightness)
        fname = "img_{:02d}_{}_easy.jpg".format(idx, label)
        cv2.imwrite(os.path.join(OUT_DIR, fname), img)
        ground_truth.append((fname, label))
        idx += 1

    for colour, label in [("red", "red"), ("red", "red"), ("red", "red"), ("green", "green"), ("green", "green"), ("green", "green"), (None, "none"), (None, "none")]:
        img = make_underwater_background("medium")
        if colour:
            radius = random.randint(12, 25)
            pos = (random.randint(60, IMG_W - 60), random.randint(60, IMG_H - 60))
            brightness = random.randint(150, 220)
            img = draw_light(img, colour, radius, pos, brightness, water_cast=True)
        fname = "img_{:02d}_{}_med.jpg".format(idx, label)
        cv2.imwrite(os.path.join(OUT_DIR, fname), img)
        ground_truth.append((fname, label))
        idx += 1

    for i in range(2):
        img = make_underwater_background("hard")
        radius = random.randint(7, 14)
        pos = (random.randint(50, IMG_W - 50), random.randint(50, IMG_H - 50))
        brightness = random.randint(130, 180)
        img = draw_light(img, "red", radius, pos, brightness, water_cast=True)
        fname = "img_{:02d}_red_hard.jpg".format(idx)
        cv2.imwrite(os.path.join(OUT_DIR, fname), img)
        ground_truth.append((fname, "red"))
        idx += 1

    img = make_underwater_background("hard")
    radius = random.randint(15, 25)
    pos = (random.randint(80, IMG_W - 80), random.randint(80, IMG_H - 80))
    img = draw_light(img, "red", radius, pos, brightness=200, water_cast=True, occlusion=True)
    fname = "img_{:02d}_red_occluded.jpg".format(idx)
    cv2.imwrite(os.path.join(OUT_DIR, fname), img)
    ground_truth.append((fname, "red"))
    idx += 1

    img = make_underwater_background("hard")
    radius = random.randint(8, 14)
    pos = (random.randint(50, IMG_W - 50), random.randint(50, IMG_H - 50))
    brightness = random.randint(130, 180)
    img = draw_light(img, "green", radius, pos, brightness, water_cast=True)
    fname = "img_{:02d}_green_hard.jpg".format(idx)
    cv2.imwrite(os.path.join(OUT_DIR, fname), img)
    ground_truth.append((fname, "green"))
    idx += 1

    img = make_underwater_background("hard")
    radius = random.randint(15, 25)
    pos = (random.randint(80, IMG_W - 80), random.randint(80, IMG_H - 80))
    img = draw_light(img, "amber", radius, pos, brightness=210, water_cast=True)
    fname = "img_{:02d}_amber_adversarial.jpg".format(idx)
    cv2.imwrite(os.path.join(OUT_DIR, fname), img)
    ground_truth.append((fname, "none"))
    idx += 1

    img = make_underwater_background("hard")
    fname = "img_{:02d}_none_hard.jpg".format(idx)
    cv2.imwrite(os.path.join(OUT_DIR, fname), img)
    ground_truth.append((fname, "none"))
    idx += 1

    with open("ground_truth.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "true_label"])
        for row in ground_truth:
            writer.writerow(row)

    print("Generated {} test images in '{}/'.".format(len(ground_truth), OUT_DIR))
    print("Difficulty breakdown: 6 easy, 8 medium, 6 hard.")
    print("Ground truth written to ground_truth.csv.")


if __name__ == "__main__":
    generate_set()
