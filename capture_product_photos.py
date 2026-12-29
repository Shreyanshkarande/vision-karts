"""
Builds training data for ANY product from the live camera: photos + YOLO labels, automatically.
Run (from the project folder):  python capture_product_photos.py maggie

Version 2: has "drift guards". If the tracking box slides off the product onto the wall,
a hand, or a face, the tracker is stopped immediately ("LOST") and NOTHING is saved,
so wrong boxes do not end up in the dataset.

Keys:  N = draw / redraw box (the video freezes, drag a box, press ENTER)
       P = pause / resume saving (tracking continues, nothing is saved)
       X = negative mode ON/OFF (remove the product; saves empty-label photos)
       D = delete the last 15 saved photos
       Q = quit

Tips for clean data:
  * Plain background that looks different from the product (not red/yellow walls for Maggi).
  * Keep your face and body out of the frame; hold the product with one hand only.
  * Draw the box tight around the product. Move it slowly.
  * Watch the green box. If it is off the product, press P, then N to redraw.

Photos go into yolo_dataset/images/{train,val} and labels/{train,val}.
"""
import argparse
import random
import re
import time
from pathlib import Path

import cv2

DATA = Path("yolo_dataset")
EVERY = 4             # save one photo every 4th frame
VAL_RATIO = 0.15      # 15% of the photos go to the validation set
UNDO_COUNT = 15

# Drift guards (make stricter or looser if you get too many / too few "LOST")
MIN_COLOR_SIM = 0.35  # color similarity to the first box, 0..1 (higher = stricter)
MAX_JUMP = 0.20       # max centre move between frames, as a fraction of frame width
MIN_SIZE = 0.25       # box area must stay between 0.25x ...
MAX_SIZE = 4.0        # ... and 4x of the first box


def read_class_id(name):
    yaml_path = DATA / "data.yaml"
    if not yaml_path.exists():
        raise SystemExit(f"{yaml_path} not found. Run this from the project folder.")
    names = {}
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\d+)\s*:\s*(\S+)\s*$", line)
        if m:
            names[m.group(2).lower()] = int(m.group(1))
    if name.lower() not in names:
        raise SystemExit(f"'{name}' is not in data.yaml. Available: {', '.join(names)}")
    return names[name.lower()]


def make_tracker():
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise SystemExit("CSRT tracker not found. Run: pip install opencv-contrib-python")


def box_hist(frame, box):
    H, W = frame.shape[:2]
    x, y, w, h = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def save(frame, box, tag, saved, name, class_id):
    split = "val" if random.random() < VAL_RATIO else "train"
    img_dir = DATA / "images" / split
    lbl_dir = DATA / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_new_{tag}_{int(time.time() * 1000)}"
    img_path = img_dir / f"{stem}.jpg"
    lbl_path = lbl_dir / f"{stem}.txt"
    cv2.imwrite(str(img_path), frame)
    if box is None:
        label = ""                       # negative sample: empty label file
    else:
        H, W = frame.shape[:2]
        x, y, w, h = box
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(W), x + w), min(float(H), y + h)
        bw, bh = x2 - x1, y2 - y1
        label = (f"{class_id} {(x1 + bw / 2) / W:.6f} {(y1 + bh / 2) / H:.6f} "
                 f"{bw / W:.6f} {bh / H:.6f}\n")
    lbl_path.write_text(label)
    saved.append((img_path, lbl_path, tag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="product name from data.yaml, e.g. maggie")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    name = a.name.lower()
    class_id = read_class_id(name)
    print(f"Capturing '{name}' (class id {class_id})")

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {a.camera}. Try --camera 1.")

    win = f"{name} capture"
    tracker, tracking, neg, paused = None, False, False, False
    lost_reason = ""
    saved = []
    frame_no = 0
    box = None
    ref_hist, init_area, prev_center = None, 1.0, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        raw = frame.copy()
        H, W = frame.shape[:2]

        if tracking:
            t_ok, tb = tracker.update(frame)
            reason = ""
            if not t_ok:
                reason = "tracker lost the product"
            else:
                x, y, w, h = tb
                center = (x + w / 2, y + h / 2)
                ratio = (w * h) / init_area
                hist = box_hist(raw, tb)
                sim = cv2.compareHist(ref_hist, hist, cv2.HISTCMP_CORREL) if hist is not None else 0.0
                if w < 15 or h < 15 or w * h > 0.8 * W * H:
                    reason = "box size is not valid"
                elif ratio < MIN_SIZE or ratio > MAX_SIZE:
                    reason = "box size changed too much"
                elif prev_center is not None and (
                        abs(center[0] - prev_center[0]) > MAX_JUMP * W
                        or abs(center[1] - prev_center[1]) > MAX_JUMP * W):
                    reason = "box jumped"
                elif sim < MIN_COLOR_SIM:
                    reason = "box left the product (colour changed)"
            if reason:
                tracking, box = False, None
                lost_reason = reason
            else:
                box = tb
                prev_center = center
                lost_reason = ""
                if frame_no % EVERY == 0 and not paused:
                    save(raw, box, "pos", saved, name, class_id)
                x, y, w, h = map(int, box)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, name, (x, max(15, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if neg and not paused and frame_no % (EVERY * 2) == 0:
            save(raw, None, "neg", saved, name, class_id)

        pos_n = sum(1 for s in saved if s[2] == "pos")
        neg_n = sum(1 for s in saved if s[2] == "neg")
        if neg:
            status = f"NEGATIVE mode (remove the {name})"
        elif tracking:
            status = "TRACKING (saving paused)" if paused else "TRACKING"
        else:
            status = "Press N to draw a box"
        color = (0, 165, 255) if neg else ((0, 255, 0) if tracking else (0, 0, 255))
        cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"{name} photos: {pos_n}   negative: {neg_n}", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if lost_reason:
            cv2.putText(frame, f"LOST ({lost_reason}) - press N, redraw the box", (10, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, "N=box  P=pause saving  X=negative  D=undo  Q=quit", (10, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("n"):
            neg = False
            roi = cv2.selectROI(win, raw, False)
            if roi[2] > 10 and roi[3] > 10:
                ref_hist = box_hist(raw, roi)
                if ref_hist is not None:
                    tracker = make_tracker()
                    tracker.init(raw, roi)
                    init_area = float(roi[2] * roi[3])
                    prev_center = (roi[0] + roi[2] / 2, roi[1] + roi[3] / 2)
                    tracking, lost_reason = True, ""
        elif key == ord("p"):
            paused = not paused
        elif key == ord("x"):
            neg = not neg
            if neg:
                tracking = False
        elif key == ord("d"):
            for _ in range(min(UNDO_COUNT, len(saved))):
                img_p, lbl_p, _tag = saved.pop()
                img_p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
            print(f"Deleted the last {UNDO_COUNT} photos.")

    cap.release()
    cv2.destroyAllWindows()
    pos_n = sum(1 for s in saved if s[2] == "pos")
    neg_n = sum(1 for s in saved if s[2] == "neg")
    print(f"Saved this run: {pos_n} {name} photos, {neg_n} negative photos.")
    print("Target: at least 300 photos of the product and 100 negative photos in total.")


if __name__ == "__main__":
    main()