# vision-karts
Vision Karts is a computer vision based checkout system. A webcam or CCTV camera detects the customer's face and the products they pick up, adds them to a cart, and generates a bill automatically once the customer leaves the camera view. The bill is saved as a text and CSV file and emailed to the customer
# Vision Karts

Vision Karts is a camera-based automatic checkout prototype. A webcam or CCTV camera recognizes the customer's face and the products they pick up, adds them to a cart, and generates a bill automatically once the customer leaves the camera view. The bill is saved as a text and CSV file and emailed to the customer.

## How it works

1. The customer's face is recognized from a photo enrolled in advance.
2. YOLO11 detects products in the camera frame. A product is added to the cart after it is seen in several consecutive detection rounds.
3. A live bill is shown on screen while shopping.
4. When the customer and products leave the camera view for a few seconds, the bill is generated automatically.
5. The bill is emailed to the customer's address from `data/customers.csv`. If the customer is not found, it goes to the default address.

## Requirements

- Python 3.8 or newer
- A webcam, or an RTSP-enabled CCTV camera
- A trained product model at `trained-model/best.pt` (see below)

## Installation

```bash
git clone https://github.com/<your-username>/Vision-Karts.git
cd Vision-Karts
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`face-recognition` depends on `dlib`, which can be difficult to install on Windows. If the install fails, check the dlib installation guide for your Python version.

## Model

The trained model (`best.pt`) is not stored in this repository because of its size. Download it from the Releases page and place it at:

```
trained-model/best.pt
```

To train your own model, see [Training](#training).

## Setup

### 1. Product prices

Edit `src/prices.csv` to set product names and prices. Product names must match the class names used by the trained model.

### 2. Customers

Create `data/customers.csv` with one customer per row. The `customer` value must match the name used when enrolling the face:

```csv
customer,email
alice,alice@example.com
bob,bob@example.com
```

### 3. Enroll a customer's face

Seat the customer in front of the camera and run:

```bash
python live_demo.py --enroll alice
```

Press **SPACE** to save the photo to `data/customers/alice.jpg`. Press **Q** to cancel. Use `--camera 1` to choose another camera.

Restart `live_demo.py` after enrolling, because face data is loaded at startup. The list of enrolled customers is printed when it starts.

### 4. Email sender

Bills are sent from a Gmail account using an App Password. Use a dedicated shop account, not a personal one. Enable 2-Step Verification on the account and create an App Password.

Set the credentials with environment variables:

```powershell
$env:VK_EMAIL = "shop.account@gmail.com"
$env:VK_APP_PASSWORD = "your-app-password"
```

Or create `email_config.json` in the project root:

```json
{
  "email": "shop.account@gmail.com",
  "app_password": "your-app-password"
}
```

Do not commit `email_config.json`. It is listed in `.gitignore`.

If no credentials are set, the bill opens in a Gmail compose window in your browser and you send it manually. In this mode the bill is not attached, and only the first 1200 characters of the bill are included in the email body.

To test the email setup:

```bash
python live_demo.py --test-email --email you@example.com
```

## Usage

Start the live system with the default webcam:

```bash
python live_demo.py
```

Use an RTSP camera:

```bash
python live_demo.py --camera "rtsp://user:password@192.168.1.10:554/stream1"
```

Common options:

| Option | Default | Description |
|---|---|---|
| `--camera` | `0` | Webcam number or RTSP URL |
| `--confidence` | `0.5` | Minimum detection confidence |
| `--exit-seconds` | `5` | Seconds without a customer or product in view before the bill is generated |
| `--keep-running` | off | Keep running after a bill is generated, for the next customer |
| `--email` | `you@example.com` | Default recipient when the customer is not in `data/customers.csv` |
| `--enroll NAME` | | Enroll a customer's face |
| `--test-email` | | Send a test email and exit |

Press **Q** in the camera window to save the current bill and quit.

Bills are saved in the `bills/` folder as `bill_YYYYMMDD_HHMMSS.txt` and `.csv`.

## Project structure

```
Vision-Karts/
├── live_demo.py                  # Main program
├── train_model.py                # Model training (optional)
├── capture_product_photos.py     # Product photo capture (optional)
├── requirements.txt
├── src/
│   └── prices.csv                # Product prices
├── trained-model/
│   └── best.pt                   # Trained model (from Releases)
├── data/                         # Not in repo: customers.csv and enrolled faces
├── bills/                        # Generated bills
└── vision_karts/
    ├── core/
    │   ├── product_detector.py   # YOLO11 product detection
    │   ├── customer_tracker.py   # Face recognition
    │   └── billing_engine.py     # Bill calculation
    └── accelerators/             # Acceleration helper used by the detector
```

## Training

To train a custom product model:

1. Put labeled images in YOLO format.
2. Update the paths in `train_model.py` if needed.
3. Run:

```bash
python train_model.py
```

The best weights are copied to `trained-model/best.pt`.

## Limitations

- This is a prototype for a single camera and a single shopping area.
- Products must be clearly visible to the camera, and detection accuracy depends on lighting and the training data.
- Customer identification depends on face recognition, which works best with a clear, front-facing photo.
- Customers who are not enrolled are billed to the default email address.
- Products are not verified by a weight sensor.

## Privacy

This system uses face recognition and stores customer emails. Get customer consent before enrolling their face. Keep `data/`, `bills/` and `email_config.json` private.

## License

Add a `LICENSE` file to the repository and update this section with the license you choose.
