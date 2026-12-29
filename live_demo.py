"""
Vision Karts - live webcam demo (face recognition + products + persistent cart)

Keys:  B = save bill   C = clear cart   Q = save bill & quit
AUTO:  when the customer/product leaves the camera for --exit-seconds (default 5), the bill is generated and emailed,
       then the program closes itself. Use --keep-running to stay open for the next customer.

1) Register your face:   python live_demo.py --enroll karan   (SPACE = save)
2) Run live demo:        python live_demo.py
Bills are saved in:      bills/bill_<time>.txt and .csv
Email:                   python live_demo.py --email you@gmail.com  (needs VK_EMAIL, VK_APP_PASSWORD)
"""
import argparse
import csv
import json
import os
import smtplib
import time
from email.message import EmailMessage
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

from vision_karts.core import ProductDetector, BillingEngine, CustomerTracker

ROOT = Path(__file__).resolve().parent
FACES_DIR = ROOT / "data" / "customers"
BILLS_DIR = ROOT / "bills"
MODEL = ROOT / "trained-model" / "best.pt"
PRICES = ROOT / "src" / "prices.csv"

STABLE_ROUNDS = 3   # product must be seen this many detection rounds to be added
LOST_ROUNDS = 8     # product must be gone this many rounds before it can be added again


def open_camera(index):
    """index: webcam number (0, 1) or the RTSP/HTTP URL of a CCTV / IP camera."""
    index = str(index)
    if index.isdigit():
        index = int(index)
    else:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(index, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise SystemExit("Could not open the CCTV stream. Check the URL, user/password and network.")
        return cap
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Camera {index} could not be opened. Try --camera 1")
    return cap


def enroll(name, cam):
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    cap = open_camera(cam)
    print("Look at the camera. Press SPACE to save, Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(f"Enroll {name} (SPACE = save, Q = quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            path = FACES_DIR / f"{name}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"Saved {path}")
            break
        if key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


class Cart:
    """Remembers products even after they leave the camera view."""

    def __init__(self):
        self.items = Counter()
        self.streak = Counter()
        self.missing = Counter()
        self.present = {}
        self.counted = {}

    def update(self, detections):
        counts = Counter(d["class_name"] for d in detections)
        for c, n in counts.items():
            self.streak[c] += 1
            self.missing[c] = 0
            if self.streak[c] >= STABLE_ROUNDS:
                if not self.present.get(c):
                    self.present[c] = True
                    self.counted[c] = n
                    self.items[c] += n
                elif n > self.counted[c]:
                    self.items[c] += n - self.counted[c]
                    self.counted[c] = n
        for c in list(self.streak):
            if c not in counts:
                self.streak[c] = 0
                self.missing[c] += 1
                if self.missing[c] >= LOST_ROUNDS:
                    self.present[c] = False
                    self.counted[c] = 0

    def as_detections(self):
        out = []
        for c, n in self.items.items():
            out += [{"class_name": c, "confidence": 1.0}] * n
        return out

    def clear(self):
        self.__init__()


def load_emails():
    """data/customers.csv  ->  {customer_id: email}   (header: customer,email)"""
    path = ROOT / "data" / "customers.csv"
    emails = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                emails[row["customer"].strip()] = row["email"].strip()
    return emails


def get_credentials():
    """Shop's sender Gmail + App Password: environment variables first, else email_config.json"""
    sender = os.environ.get("VK_EMAIL")
    password = os.environ.get("VK_APP_PASSWORD")
    cfg = ROOT / "email_config.json"
    if (not sender or not password) and cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            sender = sender or data.get("email")
            password = password or data.get("app_password")
        except Exception as e:
            print(f"Could not read email_config.json: {e}")
    return sender, password


def test_email(to):
    sender, password = get_credentials()
    if not sender or not password:
        raise SystemExit("No sender found. Create email_config.json (see instructions) or set VK_EMAIL and VK_APP_PASSWORD.")
    print(f"Sending test email from {sender} to {to} ...")
    send_bill_email(to, "Vision Karts - test email",
                    "This is a test email from Vision Karts.\nIf you can read this, automatic bill emails will work.", [])


def send_bill_email(to, subject, body, attachments):
    sender, password = get_credentials()
    if not sender or not password:
        # No password: open Gmail compose in the browser (already logged in) with the bill filled in
        import webbrowser
        from urllib.parse import quote
        url = ("https://mail.google.com/mail/?view=cm&fs=1"
               f"&to={quote(to)}&su={quote(subject)}&body={quote(body[:1200])}")
        webbrowser.open(url)
        print("No password set: Gmail compose window opened with the bill. Just press Send.")
        return
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, to, subject
    msg.set_content(body)
    for path in attachments:
        path = Path(path)
        msg.add_attachment(path.read_bytes(), maintype="text", subtype="plain",
                           filename=path.name)
    password = password.replace(" ", "")
    errors = []
    # try port 465 (SSL) first, then port 587 (STARTTLS) in case 465 is blocked
    for port in (465, 587):
        try:
            if port == 465:
                server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20)
            else:
                server = smtplib.SMTP("smtp.gmail.com", 587, timeout=20)
                server.ehlo()
                server.starttls()
                server.ehlo()
            with server:
                server.login(sender, password)
                server.send_message(msg)
            print(f"Bill emailed to {to} (port {port})")
            return
        except Exception as e:
            errors.append(f"port {port}: {e}")
    print("Email failed -> " + " | ".join(errors))


def save_bill(billing, cart, customer, email_to=None):
    if not cart.items:
        print("Cart is empty, nothing to save.")
        return
    BILLS_DIR.mkdir(exist_ok=True)
    bill = billing.generate_bill(cart.as_detections())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt = BILLS_DIR / f"bill_{stamp}.txt"
    text = f"Customer: {customer}\nTime: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
    text += billing.format_bill(bill)
    txt.write_text(text, encoding="utf-8")
    with open(BILLS_DIR / f"bill_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["customer", "product", "quantity", "unit_price", "total"])
        for it in bill["items"]:
            w.writerow([customer, it["product"], it["quantity"], it["unit_price"], it["total"]])
        w.writerow([customer, "TOTAL", bill["item_count"], "", bill["total"]])
    print(f"Bill saved: {txt}")
    if email_to:
        send_bill_email(email_to, f"Your Vision Karts bill - Rs.{bill['total']:.2f}", text,
                        [txt, BILLS_DIR / f"bill_{stamp}.csv"])
    else:
        print("No email address for this customer, email skipped.")


def run(cam, conf, face_every, prod_every, email_default=None, exit_seconds=5.0, quit_after_bill=True):
    if not MODEL.exists():
        raise SystemExit(f"Model not found: {MODEL}  (run train_model.py first)")

    detector = ProductDetector(model_path=str(MODEL), confidence_threshold=conf,
                               use_acceleration=False, device="cpu")
    billing = BillingEngine(str(PRICES))
    tracker = CustomerTracker(known_faces_dir=str(FACES_DIR))
    cart = Cart()
    emails = load_emails()
    print(f"Known customers: {list(tracker.known_encodings.keys())}")
    _s, _p = get_credentials()
    if _s and _p:
        print(f"Email mode: AUTOMATIC (bills are sent from {_s} without any click)")
    else:
        print("Email mode: MANUAL (no sender set, Gmail compose window will open)")

    cap = open_camera(cam)
    scale = 0.5
    frame_no = 0
    faces, products = [], []
    customer = "Unknown"
    t_prev, fps = time.time(), 0.0
    last_seen = time.time()
    notice, notice_until = "", 0.0
    closing_at = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        if frame_no % face_every == 0:
            small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
            faces = tracker.track_customers(small)
            known = [f["customer_id"] for f in faces if f["customer_id"]]
            if known:
                customer = known[0]

        if frame_no % prod_every == 0:
            products, _ = detector.detect(frame)
            cart.update(products)

        # AUTO BILL: customer (face or product) gone from camera for exit_seconds -> bill + email
        present = bool(faces) or bool(products)
        now_t = time.time()
        if present:
            last_seen = now_t
        elif cart.items and now_t - last_seen >= exit_seconds:
            print("Customer left the camera view - generating bill...")
            save_bill(billing, cart, customer, emails.get(customer) or email_default)
            notice, notice_until = f"Bill generated for {customer}", now_t + 5
            if quit_after_bill:
                notice = f"Bill generated for {customer} - closing"
                closing_at = now_t + 2.0
            cart.clear()
            customer = "Unknown"
            products = []
            last_seen = now_t

        for f in faces:
            top, right, bottom, left = [int(v / scale) for v in f["location"]]
            name = f["customer_id"] or "Unknown"
            color = (0, 200, 0) if f["customer_id"] else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        for p in products:
            x1, y1, x2, y2 = map(int, p["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
            cv2.putText(frame, f"{p['class_name']} {p['confidence']:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 160, 0), 2)

        # cart bill (persistent)
        bill = billing.generate_bill(cart.as_detections())
        cv2.putText(frame, f"Customer: {customer}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y = 50
        for item in bill["items"]:
            cv2.putText(frame, f"{item['quantity']}x {item['product']}  Rs.{item['total']:.2f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 24
        cv2.putText(frame, f"TOTAL: Rs.{bill['total']:.2f}", (10, y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if cart.items and not present:
            left = max(0.0, exit_seconds - (time.time() - last_seen))
            cv2.putText(frame, f"Customer left - billing in {left:.0f}s", (10, y + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        if time.time() < notice_until:
            cv2.putText(frame, notice, (10, frame.shape[0] - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "B=save bill  C=clear  Q=quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"FPS {fps:.1f}", (frame.shape[1] - 120, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("Vision Karts Live", frame)
        if closing_at and time.time() >= closing_at:
            print("Bill done, closing camera.")
            break
        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            save_bill(billing, cart, customer, emails.get(customer) or email_default)
        elif key == ord("c"):
            cart.clear()
            print("Cart cleared.")
        elif key == ord("q"):
            save_bill(billing, cart, customer, emails.get(customer) or email_default)
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enroll", metavar="NAME")
    ap.add_argument("--camera", default="0", help="webcam number (0, 1) or RTSP URL of a CCTV camera")
    ap.add_argument("--confidence", type=float, default=0.5)
    ap.add_argument("--face-every", type=int, default=5)
    ap.add_argument("--prod-every", type=int, default=3)
    ap.add_argument("--test-email", action="store_true", help="send a test email to --email and exit")
    ap.add_argument("--keep-running", action="store_true", help="do not quit after the automatic bill (wait for the next customer)")
    ap.add_argument("--exit-seconds", type=float, default=5.0, help="seconds without customer/product in view before the bill is generated automatically")
    ap.add_argument("--email", default="karandeshreyansh18@gmail.com", help="send bill to this address (if customer has none in data/customers.csv)")
    a = ap.parse_args()
    if a.test_email:
        test_email(a.email)
    elif a.enroll:
        enroll(a.enroll, a.camera)
    else:
        run(a.camera, a.confidence, a.face_every, a.prod_every, a.email, a.exit_seconds, not a.keep_running)
