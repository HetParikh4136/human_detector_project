# 🚶‍♂️ Human Detector and Counter

A Django-based web application that detects and counts people in uploaded images in real-time. It uses **OpenCV's Deep Neural Network (DNN)** module integrated with the **YOLOv3 (You Only Look Once)** object detection model.

---

## 🚀 How It Works

The application implements human detection using a deep learning pipeline:

1. **User Upload**: A user uploads an image via the web interface built with a clean HTML5 template ([home.html](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/templates/detector/home.html)).
2. **File Handling**: The image is saved locally to Django's `MEDIA_ROOT` via `FileSystemStorage` inside [views.py](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/detector/views.py).
3. **YOLO Model Initialization**:
   - The application loads the pre-trained **YOLOv3** network from the [yolo_model](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/yolo_model) folder, which includes:
     - Config: [yolov3.cfg](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/yolo_model/yolov3.cfg) (defines the darknet architecture).
     - Weights: [yolov3.weights](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/yolo_model/yolov3.weights) (pre-trained weights on the COCO dataset).
     - Labels: [coco.names](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/yolo_model/coco.names) (labels mapping object indices).
   - The network is loaded into memory using `cv2.dnn.readNetFromDarknet`.
4. **Image Preprocessing & Inference**:
   - The image is converted into a 4D blob using `cv2.dnn.blobFromImage` (resizing to 416x416, scaling pixels by 1/255, and swapping R and B channels).
   - The blob is fed into the network, and a forward pass is run to get outputs from the unconnected output layers.
5. **Post-Processing**:
   - The code iterates through the detections, identifying objects where the class ID is `0` (representing a `person` in the COCO dataset) and the confidence score is greater than `0.5` (50%).
   - **Non-Maxima Suppression (NMS)** is applied using `cv2.dnn.NMSBoxes` with a confidence threshold of `0.5` and an NMS threshold of `0.4` to filter out overlapping bounding boxes for the same person.
6. **Result Rendering**:
   - Bounding boxes are drawn onto the image using `cv2.rectangle` with a green border.
   - The processed image is saved with a `processed_` prefix under `media/`.
   - The view passes the `human_count`, `original_image` URL, and `processed_image` URL back to the template context to display the comparison on the webpage.

---

## 📂 Project Structure

```text
human_detector_project/
│
├── manage.py                     # Django CLI command utility
├── requirements.txt              # List of dependencies to install
│
├── human_detector_project/       # Project configuration directory
│   ├── __init__.py
│   ├── asgi.py
│   ├── settings.py               # Settings (media, static, apps config)
│   ├── urls.py                   # Main routing (includes detector.urls and serves media)
│   └── wsgi.py
│
├── detector/                     # The human detector Django app
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── migrations/
│   ├── models.py
│   ├── urls.py                   # App routing (maps root URL to home view)
│   └── views.py                  # Core logic (OpenCV & YOLOv3 image processing)
│
├── templates/
│   └── detector/
│       └── home.html             # HTML user interface for upload & result display
│
├── yolo_model/                   # YOLOv3 weights, configuration, and labels
│   ├── coco.names
│   ├── yolov3.cfg
│   └── yolov3.weights
│
└── media/                        # Directory where uploaded and processed images are stored
```

---

## 🛠️ Step-by-Step Run Instructions

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Clone/Open the Project Directory
Navigate to the root directory containing [manage.py](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/manage.py):
```bash
cd /mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project
```

### 3. Create and Activate a Virtual Environment (Recommended)
This isolates the project dependencies from your system libraries:
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 4. Install Dependencies
Install all required libraries using the [requirements.txt](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/requirements.txt):
```bash
pip install -r requirements.txt
```
This installs:
- **Django**: The web framework framework.
- **opencv-python**: OpenCV for image loading, processing, and running the DNN.
- **numpy**: Matrix math operations utilized by OpenCV.

### 5. Setup YOLOv3 Model Weights
The weights file (`yolov3.weights`) is located inside the [yolo_model](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/yolo_model) folder. Ensure the file exists and is intact (around 248 MB).
If you ever need to redownload the weights, you can obtain them using `wget` or by visiting the official page:
```bash
wget -P yolo_model/ https://pjreddie.com/media/files/yolov3.weights
```

### 6. Run Database Migrations
Set up the initial SQLite database:
```bash
python manage.py migrate
```

### 7. Run the Development Server
Start the Django local development server:
```bash
python manage.py runserver
```

Once running, the terminal will display the local URL. Open your web browser and navigate to:
```
http://127.0.0.1:8000/
```

---

## 🎨 User Interface & Usage

1. Open `http://127.0.0.1:8000/` in your browser.
2. Click **"Browse..."** or **"Choose File"** and upload a JPG/PNG image containing people.
3. Click the **"Detect Humans"** button.
4. The page will reload and show:
   - A red heading indicating how many humans were detected (e.g. **"Detection Result: 3 Human(s) Found!"**).
   - Side-by-side or stacked container showcasing the **Original Image** vs. the **Processed Image** with bright green bounding boxes enclosing each detected person.

---

## ⚙️ Configuration & Fine-Tuning

You can customize the detection parameters in [detector/views.py](file:///mnt/7790510d-4770-48c8-8386-0a70be65da14/Python_projects/human_detection/human_detector_project/detector/views.py):

* **Confidence Threshold** (Line 115): Controls how confident the model needs to be to classify a detection as a person.
  ```python
  if class_id == 0 and confidence > 0.5: # Change 0.5 to adjust confidence threshold
  ```
* **NMS (Non-Maxima Suppression) Threshold** (Line 129): Controls overlapping threshold to suppress redundant bounding boxes.
  ```python
  idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4) # Adjust 0.4 (IOU threshold)
  ```
