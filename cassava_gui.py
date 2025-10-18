import sys, os, csv, json, time
from datetime import datetime
from collections import defaultdict, deque, OrderedDict

import numpy as np
import cv2
from keras.models import load_model
from PyQt5 import QtCore, QtGui, QtWidgets

# ==========================================================
#               STABLE CENTROID TRACKER
# ==========================================================
class CentroidTracker:
    """
    Sticky centroid tracker for cassava roots.
    - Each cassava gets one unique ID per appearance in view.
    - ID stays constant until cassava fully disappears for `maxDisappeared` frames.
    - New ID assigned only after all previous cassavas leave view.
    """
    def __init__(self, maxDisappeared=60, smooth_factor=0.9):
        self.nextObjectID = 1
        self.objects = OrderedDict()      # objectID -> centroid (np.array)
        self.disappeared = OrderedDict()  # objectID -> frames since seen
        self.maxDisappeared = maxDisappeared
        self.smooth_factor = float(np.clip(smooth_factor, 0.0, 0.99))

    def register(self, centroid):
        """Assign a new ID to a new cassava centroid."""
        self.objects[self.nextObjectID] = np.array(centroid, dtype="float")
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        """Remove a cassava that has left view."""
        if objectID in self.objects:
            del self.objects[objectID]
            del self.disappeared[objectID]

    def update(self, rects):
        """
        Update tracked cassavas given list of detection boxes.
        rects: list of (x, y, w, h)
        """
        # --- no detections this frame ---
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # --- compute centroids of all detections ---
        inputCentroids = np.zeros((len(rects), 2), dtype="float")
        for i, (x, y, w, h) in enumerate(rects):
            inputCentroids[i] = (x + w / 2.0, y + h / 2.0)

        # --- if no objects yet, register all detections ---
        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i])
            return self.objects

        # --- match existing objects to new detections ---
        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())

        # compute distance matrix between tracked centroids and detections
        D = np.linalg.norm(np.expand_dims(objectCentroids, 1) - inputCentroids, axis=2)

        # sort by smallest distances
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        usedRows, usedCols = set(), set()

        for (row, col) in zip(rows, cols):
            if row in usedRows or col in usedCols:
                continue
            objectID = objectIDs[row]
            dist = D[row, col]

            # --- keep same ID if within tolerance ---
            if dist < 150:  # pixel tolerance for same cassava
                old_centroid = self.objects[objectID]
                new_centroid = inputCentroids[col]
                self.objects[objectID] = (
                    self.smooth_factor * old_centroid +
                    (1.0 - self.smooth_factor) * new_centroid
                )
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

        # --- mark unmatched tracked objects as disappeared ---
        unusedRows = set(range(0, D.shape[0])).difference(usedRows)
        for row in unusedRows:
            objectID = objectIDs[row]
            self.disappeared[objectID] += 1
            if self.disappeared[objectID] > self.maxDisappeared:
                self.deregister(objectID)

        # --- register new detections only if all old objects are gone ---
        unusedCols = set(range(0, D.shape[1])).difference(usedCols)
        if len(self.objects) == 0:
            for col in unusedCols:
                self.register(inputCentroids[col])

        return self.objects




# ==========================================================
#               CONSTANTS / CONFIG
# ==========================================================
DETECTION_PB   = "frozen_inference_graph.pb"
DETECTION_PBTX = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
COLOR_MODEL    = "cassava_color_cnn.h5"
AE_MODEL       = "cassava_autoencoder.h5"

COLOR_LABELS     = ["dark_brown", "light_brown", "white", "yellow"]
COLOR_INPUT_SIZE = 229
AE_INPUT_SIZE    = 128
CONF_THRESHOLD   = 0.5

KNOWN_DISTANCE_CM = 44
KNOWN_WIDTH_CM    = 5.8
CALIB_FILE        = "calibration.json"
RUNS_DIR          = "cassava_logs"

# anti-jitter UI hold
STABLE_HOLD_TIME = 10.0

# Conveyor direction & WIDE permanent zone (top→bottom flow)
CONVEYOR_DIRECTION = "top_bottom"
MEAS_ZONE_Y1_RATIO = 0.30   # widened band (start)
MEAS_ZONE_Y2_RATIO = 0.70   # widened band (end)


# ==========================================================
#               FILE HELPERS
# ==========================================================
def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def save_calibration(focal_length: float):
    with open(CALIB_FILE, "w") as f:
        json.dump({"focal_length": float(focal_length)}, f)

def load_calibration():
    if os.path.exists(CALIB_FILE):
        with open(CALIB_FILE, "r") as f:
            return float(json.load(f)["focal_length"])
    return None

def setup_output(plot_dir, defaults=None):
    images_dir = os.path.join(plot_dir, "images")
    ensure_dir(images_dir)

    cfg_path = os.path.join(plot_dir, "config.json")
    if defaults is None:
        defaults = {"AE_THRESHOLD": 0.015, "GRACE_PERIOD": 1.0, "SMOOTHING_WINDOW": 5}
    if not os.path.exists(cfg_path):
        with open(cfg_path, "w") as f:
            json.dump(defaults, f, indent=2)
        config = defaults.copy()
    else:
        with open(cfg_path, "r") as f:
            config = json.load(f)

    csv_path = os.path.join(plot_dir, "measurements.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp","length_cm","thickness_cm",
                "volume_cm3","volume_err","shape",
                "color","color_conf","ae_error","frame_image_path"
            ])
        saved_count = 0
    else:
        with open(csv_path, "r") as f:
            saved_count = max(0, sum(1 for _ in f) - 1)

    return images_dir, csv_path, saved_count, cfg_path, config
def get_last_cassava_id(csv_path):
    if not os.path.exists(csv_path):
        return 0
    last_id = 0
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 10:
                continue
            fpath = row[-1]
            base = os.path.basename(fpath)
            if "_ID" in base:
                try:
                    num = int(base.split("_ID")[-1].split(".")[0])
                    last_id = max(last_id, num)
                except ValueError:
                    continue
    return last_id

# ==========================================================
#               VISION HELPERS
# ==========================================================
def pixel_to_cm(pixels, focal_length):
    return (pixels * KNOWN_DISTANCE_CM) / max(focal_length or 1e-6, 1e-6)
# ==========================================================
#                SIMPLE VOLUME ESTIMATOR
# ==========================================================
def estimate_volume(length_cm, thickness_cm, shape="Cylindrical", error_fraction=0.02):
    """
    Estimate cassava volume (cm³) using shape-dependent geometry.
    Assumes approximate revolution symmetry.
    """
    r = thickness_cm / 2.0
    L = length_cm
    if shape == "Conical":
        V = (1/3.0) * np.pi * (r**2) * L
    elif shape == "Conical-Cylindrical":
        V = ((2/3.0) * np.pi * (r**2) * L)
    else:
        V = np.pi * (r**2) * L
    err = V * error_fraction
    return V, err


def is_cassava_error(image, autoencoder):
    if image is None or image.size == 0:
        return None
    img = cv2.resize(image, (AE_INPUT_SIZE, AE_INPUT_SIZE)).astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    reconstructed = autoencoder.predict(img, verbose=0)
    return float(np.mean((reconstructed - img) ** 2))

def classify_color(image, color_model):
    if image is None or image.size == 0:
        return "Uncertain", 0.0
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img_rgb, (COLOR_INPUT_SIZE, COLOR_INPUT_SIZE)).astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    preds = color_model.predict(img, verbose=0)
    idx = int(np.argmax(preds, axis=1)[0])
    conf = float(np.max(preds))
    return COLOR_LABELS[idx], conf

def classify_shape_and_axes(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "No shape", mask, None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 3000:
        return "Too small", mask, None

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest], -1, 255, cv2.FILLED)

    rect = cv2.minAreaRect(largest)
    (cx, cy), (W_rot, H_rot), angle = rect
    length = max(W_rot, H_rot)
    thickness = min(W_rot, H_rot)
    aspect_ratio = length / max(thickness, 1e-6)

    area = cv2.contourArea(largest)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0

    if aspect_ratio > 3.5 and solidity > 0.85:
        shape = "Conical"
    elif 2.2 < aspect_ratio <= 3.5 and solidity > 0.8:
        shape = "Conical-Cylindrical"
    elif aspect_ratio <= 2.2 and solidity > 0.75:
        shape = "Cylindrical"
    else:
        shape = "Irregular"
    return shape, clean_mask, rect

def clamp_box(box, W, H):
    x, y, w, h = box
    x = max(0, x); y = max(0, y)
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return int(x), int(y), int(w), int(h)

def safe_detect(model, frame, conf):
    try:
        classes, scores, boxes = model.detect(frame, confThreshold=conf)
        if classes is None or boxes is None or len(classes) == 0:
            return [], [], []
        return classes.flatten().tolist(), scores.flatten().tolist(), boxes.tolist()
    except Exception:
        return [], [], []


# ==========================================================
#               CALIBRATION HELPERS / DIALOG
# ==========================================================
def get_object_width_in_pixels(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, frame
    c = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect).astype(int)
    disp = frame.copy()
    cv2.drawContours(disp, [box], 0, (0, 255, 0), 2)
    (W_rot, H_rot) = rect[1]
    width_px = max(W_rot, H_rot)
    cv2.putText(disp, f"Width: {width_px:.1f}px",
                (int(rect[0][0]), int(rect[0][1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return width_px, disp

class CalibrationDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration")
        self.resize(800, 600)

        v = QtWidgets.QVBoxLayout(self)

        h = QtWidgets.QHBoxLayout()
        self.btn_use_existing = QtWidgets.QPushButton("Use Saved Calibration")
        self.btn_new = QtWidgets.QPushButton("New Calibration")
        h.addWidget(self.btn_use_existing); h.addWidget(self.btn_new)
        v.addLayout(h)

        self.lbl_info = QtWidgets.QLabel(
            f"Place an object of width {KNOWN_WIDTH_CM} cm at {KNOWN_DISTANCE_CM} cm\n"
            f"Use 'Capture' to measure width in pixels."
        )
        v.addWidget(self.lbl_info)

        self.preview = QtWidgets.QLabel("Camera preview will appear here…")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumHeight(400)
        v.addWidget(self.preview)

        h2 = QtWidgets.QHBoxLayout()
        self.btn_open_cam = QtWidgets.QPushButton("Open Camera")
        self.btn_capture = QtWidgets.QPushButton("Capture")
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_ok = QtWidgets.QPushButton("OK")
        for b in (self.btn_open_cam, self.btn_capture, self.btn_pause):
            h2.addWidget(b)
        h2.addStretch(1); h2.addWidget(self.btn_ok)
        v.addLayout(h2)

        self.cap = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.focal_length = None
        self.last_disp = None
        self.paused = False
    
        # Flag to allow initial detection at startup
        self.first_run = True
        self.btn_use_existing.clicked.connect(self.use_existing)
        self.btn_new.clicked.connect(lambda: QtWidgets.QMessageBox.information(
            self, "New Calibration", "Open camera, place the reference object, then click 'Capture'."))
        self.btn_open_cam.clicked.connect(self.open_cam)
        self.btn_capture.clicked.connect(self.capture_width)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_ok.clicked.connect(self.accept)

        self.use_existing()

    def use_existing(self):
        fl = load_calibration()
        if fl is None:
            QtWidgets.QMessageBox.warning(self, "Calibration", "No saved calibration found. Do a new calibration.")
        else:
            self.focal_length = fl
            QtWidgets.QMessageBox.information(self, "Calibration", f"Loaded focal length: {fl:.2f}")

    def open_cam(self):
        if self.cap: return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            QtWidgets.QMessageBox.critical(self, "Camera", "Cannot access webcam.")
            return
        self.timer.start(30)

    def on_timer(self):
        if not self.cap: return
        ret, frame = self.cap.read()
        if not ret: return
        _, annotated = get_object_width_in_pixels(frame)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.preview.width(), self.preview.height(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.preview.setPixmap(pix)
        self.last_disp = frame

    def capture_width(self):
        if self.last_disp is None:
            QtWidgets.QMessageBox.warning(self, "Capture", "No frame yet. Open camera first.")
            return
        px_width, _ = get_object_width_in_pixels(self.last_disp)
        if px_width is None:
            QtWidgets.QMessageBox.warning(self, "Capture", "Could not detect reference object.")
            return
        fl = (px_width * KNOWN_DISTANCE_CM) / KNOWN_WIDTH_CM
        self.focal_length = float(fl)
        save_calibration(self.focal_length)
        QtWidgets.QMessageBox.information(
            self, "Calibration",
            f"Captured width {px_width:.1f}px → focal length {self.focal_length:.2f}"
        )

    def toggle_pause(self):
        if not self.paused:
            self.paused = True
            self.timer.stop()
            self.btn_pause.setText("Resume")
        else:
            self.paused = False
            self.timer.start(30)
            self.btn_pause.setText("Pause")

    def accept(self):
        if self.focal_length is None:
            QtWidgets.QMessageBox.warning(self, "Calibration", "Choose existing or perform new calibration first.")
            return
        self.close()

    def closeEvent(self, e):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        super().closeEvent(e)


# ==========================================================
#               VARIETY / PLOT DIALOG
# ==========================================================
class VarietyPlotDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Variety & Plot")
        self.resize(500, 220)

        v = QtWidgets.QFormLayout(self)

        ensure_dir(RUNS_DIR)
        self.cmb_variety = QtWidgets.QComboBox()
        self.cmb_variety.addItem("— Select existing —")
        varieties = sorted([d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d))])
        for vname in varieties:
            self.cmb_variety.addItem(vname)

        self.txt_new_variety = QtWidgets.QLineEdit()
        self.txt_new_variety.setPlaceholderText("Or type a NEW variety (no spaces)")

        self.cmb_plot = QtWidgets.QComboBox()
        self.cmb_plot.addItem("— Select existing —")
        self.txt_new_plot = QtWidgets.QLineEdit()
        self.txt_new_plot.setPlaceholderText("Or type NEW plot number (e.g. 1)")
        self.cmb_variety.currentIndexChanged.connect(self.refresh_plots)

        v.addRow("Existing Variety:", self.cmb_variety)
        v.addRow("New Variety:", self.txt_new_variety)
        v.addRow("Existing Plot:", self.cmb_plot)
        v.addRow("New Plot #:", self.txt_new_plot)

        h = QtWidgets.QHBoxLayout()
        self.btn_ok = QtWidgets.QPushButton("OK")
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        h.addStretch(1); h.addWidget(self.btn_cancel); h.addWidget(self.btn_ok)
        v.addRow(h)
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)

        self.variety = None
        self.plot = None

    def refresh_plots(self):
        self.cmb_plot.blockSignals(True)
        self.cmb_plot.clear()
        self.cmb_plot.addItem("— Select existing —")
        variety = self.cmb_variety.currentText().strip()
        if variety and not variety.startswith("—"):
            vdir = os.path.join(RUNS_DIR, variety)
            plots = sorted([d for d in os.listdir(vdir) if os.path.isdir(os.path.join(vdir, d))])
            for p in plots:
                self.cmb_plot.addItem(p)
        self.cmb_plot.blockSignals(False)

    def accept(self):
        v_existing = self.cmb_variety.currentText().strip()
        v_new = self.txt_new_variety.text().strip().replace(" ", "_")
        if v_new:
            variety = v_new
        elif v_existing and not v_existing.startswith("—"):
            variety = v_existing
        else:
            QtWidgets.QMessageBox.warning(self, "Variety", "Select an existing variety or enter a new one.")
            return

        p_existing = self.cmb_plot.currentText().strip()
        p_new_num = self.txt_new_plot.text().strip()
        if p_new_num:
            if not p_new_num.isdigit():
                QtWidgets.QMessageBox.warning(self, "Plot", "New plot must be a number (e.g. 1, 2, 3).")
                return
            plot = f"plot_{int(p_new_num)}"
        elif p_existing and not p_existing.startswith("—"):
            plot = p_existing
        else:
            QtWidgets.QMessageBox.warning(self, "Plot", "Select an existing plot or enter a new number.")
            return

        self.variety, self.plot = variety, plot
        ensure_dir(os.path.join(RUNS_DIR, self.variety, self.plot))
        super().accept()


# ==========================================================
#               VOLUME WINDOW (optional)
# ==========================================================
class VolumeWindow(QtWidgets.QDialog):
    def __init__(self, detections, frame, focal_length, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cassava Volume Measurement")
        self.resize(1000, 700)

        self.detections = detections
        self.frame = frame
        self.focal_length = focal_length

        layout = QtWidgets.QVBoxLayout(self)
        self.breakdown_box = QtWidgets.QTextEdit()
        self.breakdown_box.setReadOnly(True)
        layout.addWidget(self.breakdown_box)
        self.breakdown_box.hide()

        btn_toggle = QtWidgets.QPushButton("Pause & Show Breakdown")
        layout.addWidget(btn_toggle)
        btn_toggle.clicked.connect(self.toggle_breakdown)

        # Quick per-root breakdown
        for i, det in enumerate(self.detections, 1):
            x, y, w, h = det["bbox"]
            roi = self.frame[y:y+h, x:x+w]
            if w * h < 3000:
                continue
            shape, mask, rect = classify_shape_and_axes(roi)
            if rect is None:
                continue
            # (volume_by_profile could be added here if needed)
            L = det.get("length_cm", 0.0)
            T = det.get("thickness_cm", 0.0)
            V = det.get("volume_cm3", 0.0)

            row = QtWidgets.QHBoxLayout()
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            qimg = QtGui.QImage(mask_rgb.data, mask_rgb.shape[1], mask_rgb.shape[0],
                                mask_rgb.shape[1]*3, QtGui.QImage.Format_RGB888)
            label = QtWidgets.QLabel()
            label.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(200, 150, QtCore.Qt.KeepAspectRatio))
            row.addWidget(label)
            info = QtWidgets.QLabel(f"Cassava {i}: Volume ≈ {V:.1f} cm³ | Length ≈ {L:.1f} cm | Thickness ≈ {T:.1f} cm")
            row.addWidget(info)
            layout.addLayout(row)

        btn_save = QtWidgets.QPushButton("Save Volumes to Session")
        btn_save.clicked.connect(self.accept)
        layout.addWidget(btn_save)

    def toggle_breakdown(self):
        if self.breakdown_box.isVisible():
            self.breakdown_box.hide()
        else:
            text = "Per-slice breakdown not enabled in this simplified view."
            self.breakdown_box.setPlainText(text)
            self.breakdown_box.show()


# ==========================================================
#               MAIN APPLICATION
# ==========================================================
class CassavaApp(QtWidgets.QMainWindow):
    def __init__(self, focal_length, variety, plot, start_id=1):
        super().__init__()
        self.setWindowTitle("Cassava Detection Dashboard (Stable)")
        self.resize(1200, 800)

        self.focal_length = focal_length
        self.variety = variety
        self.plot = plot
        self.variety_dir = os.path.join(RUNS_DIR, variety)
        self.plot_dir = os.path.join(self.variety_dir, plot)
        ensure_dir(self.plot_dir)

        self.images_dir, self.csv_path, self.saved_count, self.cfg_path, self.config = setup_output(
            self.plot_dir, defaults={"AE_THRESHOLD": 0.015, "GRACE_PERIOD": 1.0, "SMOOTHING_WINDOW": 5}
        )

        # Models (SSD MobileNet + Keras heads)
        self.detection_model = cv2.dnn_DetectionModel(DETECTION_PB, DETECTION_PBTX)
        self.detection_model.setInputSize(224, 224)  # smaller = faster on CPU
        self.detection_model.setInputScale(1.0 / 127.5)
        self.detection_model.setInputMean((127.5,127.5,127.5))
        self.detection_model.setInputSwapRB(True)
        self.detection_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.detection_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        cv2.setUseOptimized(True)
        cv2.setNumThreads(4)

        self.color_model = load_model(COLOR_MODEL, compile=False)
        self.autoencoder = load_model(AE_MODEL, compile=False)

        # Tracking
        self.tracker = CentroidTracker(maxDisappeared=60, smooth_factor=0.9)
        self.tracker.nextObjectID = start_id
        self.smooth_boxes = defaultdict(lambda: deque(maxlen=10))
        self.saved_flags_by_object = {}
        self.last_saved_centroid = 0
        self.min_save_interval = 2.0  # seconds
        self.last_saved_centroid = None
        self.min_movement_px = 50  # min movement to trigger new save
        self.reset_cooldown = 3.0  # seconds before same ID can be saved again
        self.last_zone_exit = {}   # tracks when each object left the zone

        self.first_run = True
        self.last_saved_time = 0


        # Camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise IOError("❌ Cannot access webcam.")

        # State
        self.stable_detections = []
        self.last_update_time = 0
        self.detection_start_time = {}
        self.ae_history = defaultdict(lambda: deque(maxlen=self.config["SMOOTHING_WINDOW"]))
        self.current_draw_detections = []
        self.paused = False
        self.flash_active = False
        self.flash_end_time = 0

        # UI
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        ctrl = QtWidgets.QVBoxLayout()
        layout.addLayout(ctrl, 0)

        sesg = QtWidgets.QGroupBox("Session")
        il = QtWidgets.QVBoxLayout(sesg)
        self.lbl_session = QtWidgets.QLabel(f"Variety: {self.variety} | Plot: {self.plot} | FL: {self.focal_length:.2f}")
        il.addWidget(self.lbl_session)
        ctrl.addWidget(sesg)

        cfg = QtWidgets.QGroupBox("Config")
        fl = QtWidgets.QFormLayout(cfg)
        self.spin_thresh = QtWidgets.QDoubleSpinBox(); self.spin_thresh.setRange(0.0001, 0.1); self.spin_thresh.setSingleStep(0.001); self.spin_thresh.setDecimals(4)
        self.spin_grace  = QtWidgets.QDoubleSpinBox(); self.spin_grace.setRange(0.0, 5.0);   self.spin_grace.setSingleStep(0.1)
        self.spin_window = QtWidgets.QSpinBox();       self.spin_window.setRange(1, 20)
        self.spin_thresh.valueChanged.connect(lambda v: self.update_config("AE_THRESHOLD", v))
        self.spin_grace.valueChanged.connect(lambda v: self.update_config("GRACE_PERIOD", v))
        self.spin_window.valueChanged.connect(lambda v: self.update_config("SMOOTHING_WINDOW", int(v)))
        fl.addRow("AE Threshold", self.spin_thresh)
        fl.addRow("Grace Period (s)", self.spin_grace)
        fl.addRow("Smoothing Window", self.spin_window)
        ctrl.addWidget(cfg)

        act = QtWidgets.QGroupBox("Actions")
        al = QtWidgets.QVBoxLayout(act)
        self.btn_volume = QtWidgets.QPushButton("Measure Volume")
        self.btn_save   = QtWidgets.QPushButton("Save cassavas in view")
        self.btn_pause  = QtWidgets.QPushButton("Pause")
        self.btn_stop   = QtWidgets.QPushButton("Stop")
        for b in (self.btn_volume, self.btn_save, self.btn_pause, self.btn_stop):
            al.addWidget(b)
        ctrl.addWidget(act)
        self.btn_volume.clicked.connect(self.open_volume_window)
        self.btn_save.clicked.connect(self._save)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.close)

        stg = QtWidgets.QGroupBox("Status")
        sl = QtWidgets.QVBoxLayout(stg)
        self.lbl_status = QtWidgets.QLabel("Running…")
        self.lbl_counts = QtWidgets.QLabel("Cassavas: 0 | Saved: 0 | FPS: 0.0")
        sl.addWidget(self.lbl_status); sl.addWidget(self.lbl_counts)
        ctrl.addWidget(stg)
        ctrl.addStretch(1)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.video_label, 1)

        self.apply_config_to_ui()

        # Timer
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(30)  # smooth UI

        # FPS calc
        self.fps_start = time.time()
        self.frames = 0
        self.fps = 0.0

    def apply_config_to_ui(self):
        self.spin_thresh.setValue(self.config.get("AE_THRESHOLD", 0.015))
        self.spin_grace.setValue(self.config.get("GRACE_PERIOD", 1.0))
        self.spin_window.setValue(int(self.config.get("SMOOTHING_WINDOW", 5)))

    def update_config(self, key, value):
        self.config[key] = value
        if key == "SMOOTHING_WINDOW":
            for k in list(self.ae_history.keys()):
                dq = self.ae_history[k]
                self.ae_history[k] = deque(dq, maxlen=int(value))
        if hasattr(self, "cfg_path") and self.cfg_path:
            with open(self.cfg_path, "w") as f:
                json.dump(self.config, f, indent=2)

    # ================= on_timer (stable drawing + permanent zone) ================
    def on_timer(self):
        ret, frame = self.cap.read()
        if not ret:
            self.lbl_status.setText("Camera read failed.")
            return

        H, W = frame.shape[:2]
        frame_out = frame.copy()

        # --- Permanent, wide blue measurement band (no jitter) ---
        y1 = int(H * MEAS_ZONE_Y1_RATIO)
        y2 = int(H * MEAS_ZONE_Y2_RATIO)
        cv2.line(frame_out, (0, y1), (W, y1), (255, 0, 0), 4)
        cv2.line(frame_out, (0, y2), (W, y2), (255, 0, 0), 4)

        # Run detection directly on the full frame (model has internal resizing)
        classIds, confs, boxes = safe_detect(self.detection_model, frame, CONF_THRESHOLD)

        frame_detections = []
        now = time.time()

        if classIds:
            for ClassInd, conf, box in zip(classIds, confs, boxes):
                x, y, w, h = clamp_box(box, W, H)
                roi = frame[y:y+h, x:x+w]
                if w * h < 3000:
                    continue

                # AE gating
                key_id = (x//20, y//20, w//20, h//20)
                if key_id not in self.detection_start_time:
                    self.detection_start_time[key_id] = now

                ae_err = is_cassava_error(roi, self.autoencoder)
                if ae_err is None:
                    ae_err = 1.0
                if ae_err > float(self.config.get("AE_THRESHOLD", 0.015)):
                    continue

                old = self.ae_history[key_id]
                self.ae_history[key_id] = deque(old, maxlen=int(self.config["SMOOTHING_WINDOW"]))
                self.ae_history[key_id].append(ae_err)
                avg_error = sum(self.ae_history[key_id]) / len(self.ae_history[key_id])

                ok = True if (now - self.detection_start_time[key_id]) < float(self.config["GRACE_PERIOD"]) \
                     else (avg_error < float(self.config["AE_THRESHOLD"]))
                if not ok:
                    continue

                shape, mask, rect = classify_shape_and_axes(roi)
                if rect is None:
                    continue

                (_, _), (W_rot, H_rot), angle = rect
                long_px, short_px = max(W_rot, H_rot), min(W_rot, H_rot)
                length_cm    = pixel_to_cm(long_px, self.focal_length)
                thickness_cm = pixel_to_cm(short_px, self.focal_length)
                color, conf_score = classify_color(roi, self.color_model)
                # --- Compute approximate 3D volume based on shape ---
                V, Verr = estimate_volume(length_cm, thickness_cm, shape)

                det = {
                    "length_cm": float(length_cm),
                    "thickness_cm": float(thickness_cm),
                    "volume_cm3": float(V),
                    "volume_err": float(Verr),
                    "shape": shape,
                    "color": color,
                    "conf_score": float(conf_score),
                    "ae_error": float(ae_err),
                    "bbox": (x, y, w, h),
                    "rect": rect
                }
                frame_detections.append(det)

        # Keep last stable set to avoid UI jitter
        if frame_detections:
            self.stable_detections = frame_detections
            self.last_update_time = now

        # --- Update tracker with current bboxes (for centroid + ID) ---
        objects = self.tracker.update([d["bbox"] for d in frame_detections])

        # --- Auto-save when centroid is inside the band; ID drawn at centroid only ---
        # --- Only show one ID at a time (most recent cassava) ---
        if objects:
    # Get the newest (highest-numbered) cassava ID
            objectID = max(objects.keys())
            cX, cY = int(objects[objectID][0]), int(objects[objectID][1])
            cv2.circle(frame_out, (cX, cY), 6, (0, 0, 255), -1)
            cv2.putText(frame_out, f"ID {objectID}", (cX - 12, cY - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Find the nearest detection to this centroid
            det = None
            minDist = 1e9
            for d in frame_detections:
                x, y, w, h = d["bbox"]
                cx_d = x + w // 2
                cy_d = y + h // 2
                dist = (cx_d - cX)**2 + (cy_d - cY)**2
                if dist < minDist:
                    minDist = dist
                    det = d

            if det is not None:
        # --- Cassava enters zone (tip-to-tip check) ---
                x, y, w, h = det["bbox"]

                # Instead of using det["bbox"]
                cX, cY = int(objects[objectID][0]), int(objects[objectID][1])
                x = int(cX - w / 2)
                y = int(cY - h / 2)

                y_top = y
                y_bottom = y + h
                inside_zone = (y_top > y1) and (y_bottom < y2)
                # reset the save flag once the cassava leaves the zone so it can save on re-entry
                if not inside_zone:
    # record exit time only once
                    if objectID not in self.last_zone_exit:
                        self.last_zone_exit[objectID] = time.time()

    # reset save flag only after cooldown period (to avoid flicker)
                    if time.time() - self.last_zone_exit[objectID] > self.reset_cooldown:
                        self.saved_flags_by_object[objectID] = False
                else:
    # reset exit timer once cassava is back inside
                    if objectID in self.last_zone_exit:
                        del self.last_zone_exit[objectID]


                # Allow capture if first frame or new cassava fully inside zone
                # --- Capture only if new cassava enters zone or at startup ---
                if inside_zone and (self.first_run or not self.saved_flags_by_object.get(objectID, False)):
                    # --- Movement-based duplicate check ---
                    if time.time() - self.last_saved_time < self.min_save_interval:
                        pass
                    else:
                        if self.last_saved_centroid is not None:
                            dist = np.linalg.norm(np.array([cX, cY]) - np.array(self.last_saved_centroid))
                            if dist < self.min_movement_px:
                                return
                        ts = datetime.now().isoformat(timespec="seconds")
                        X, Y, Wb, Hb = clamp_box((x, y, w, h), W, H)
                        crop = frame[Y:Y+Hb, X:X+Wb]

                        fname = f"{self.variety}_{self.plot}_{ts.replace(':','-')}_ID{objectID}.jpg"
                        fpath = os.path.join(self.images_dir, fname)
                        ok = cv2.imwrite(fpath, crop)
                        if ok:
            # --- Save t---
                            with open(self.csv_path, "a", newline="") as f:
                                csv.writer(f).writerow([
                                    ts,
                                    round(det.get("length_cm", 0.0), 3),
                                    round(det.get("thickness_cm", 0.0), 3),
                                    round(det.get("volume_cm3", 0.0), 2),
                                    round(det.get("volume_err", 0.0), 2),
                                    det.get("shape", "Unknown"),
                                    det.get("color", "Unknown"),
                                    round(det.get("conf_score", 0.0), 4),
                                    round(det.get("ae_error", 0.0), 6),
                                    fpath
                                ])
                            self.saved_count += 1
                            self.saved_flags_by_object[objectID] = True
                            self.lbl_status.setText(f"💾 Auto-saved Cassava ID {objectID} | Total {self.saved_count}")
                            self.last_saved_time = time.time()

                            self.first_run = False
                            self.last_saved_centroid = (cX, cY)
                        else:
                            self.lbl_status.setText("⚠️ Failed to write image to disk.")

                    flash_color = (0, 255, 0)
                    cv2.line(frame_out, (0, y1), (W, y1), flash_color, 4)
                    cv2.line(frame_out, (0, y2), (W, y2), flash_color, 4)
                    if not inside_zone:
                        if self.saved_flags_by_object.get(objectID, False):
                            self.saved_flags_by_object[objectID] = False
                            self.last_saved_centroid = None
                    # --- Activate flash for 0.3 seconds ---
                    self.flash_active = True
                    self.flash_end_time = time.time() + 0.3



        # --- Draw detections (use stable set to prevent flicker) ---
        draw_detections = (
            self.stable_detections
            if self.stable_detections and (now - self.last_update_time <= STABLE_HOLD_TIME)
            else frame_detections
        )

        for det in draw_detections:
            x, y, w, h = det["bbox"]
            objectID = None
            for oid, centroid in self.tracker.objects.items():
                cX, cY = int(centroid[0]), int(centroid[1])
                cx_d = x + w // 2
                cy_d = y + h // 2
                if abs(cx_d - cX) < 100 and abs(cy_d - cY) < 100:
                    objectID = oid
                    break
            if objectID is not None:
                self.smooth_boxes[objectID].append((x, y, w, h))
                bx_s, by_s, bw_s, bh_s = np.mean(self.smooth_boxes[objectID], axis=0)
                x, y, w, h = int(bx_s), int(by_s), int(bw_s), int(bh_s)
            rect = det["rect"]
            box_pts = cv2.boxPoints(rect).astype(int)
            # rect is relative to ROI; map to image coords
            box_pts[:, 0] += x
            box_pts[:, 1] += y
            # Box & text
            cv2.drawContours(frame_out, [box_pts], 0, (0, 255, 255), 2)
            label_top = f"{det['shape']} | {det['color']} ({det['conf_score']:.2f}) AE={det['ae_error']:.3f}"
            label_bot = f"L:{det['length_cm']:.1f}cm  T:{det['thickness_cm']:.1f}cm"
            # top label
            tx, ty = x, max(22, y-8)
            cv2.rectangle(frame_out, (tx-2, ty-20), (tx + 8*len(label_top), ty+4), (0,0,0), -1)
            cv2.putText(frame_out, label_top, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            # bottom label
            bx, by = x, y + h + 22
            cv2.rectangle(frame_out, (bx-2, by-18), (bx + 8*len(label_bot), by+4), (0,0,0), -1)
            cv2.putText(frame_out, label_bot, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        # --- Keep green flash visible for 0.3s ---
        if self.flash_active and time.time() < self.flash_end_time:
            cv2.line(frame_out, (0, y1), (W, y1), (0, 255, 0), 4)
            cv2.line(frame_out, (0, y2), (W, y2), (0, 255, 0), 4)
        else:
            self.flash_active = False
        # FPS
        self.frames += 1
        if self.frames % 10 == 0:
            now2 = time.time()
            self.fps = 10.0 / (now2 - self.fps_start)
            self.fps_start = now2

        self.lbl_counts.setText(
            f"Cassavas: {len(draw_detections)} | Saved: {self.saved_count} | FPS: {self.fps:.1f}"
        )

        # GUI preview
        rgb = cv2.cvtColor(frame_out, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

        self.current_draw_detections = draw_detections
        self.last_frame = frame

    # ================= save / volume / pause / close ==========================
    def _save(self):
        if not hasattr(self, "last_frame") or self.last_frame is None:
            QtWidgets.QMessageBox.warning(self, "Save", "No frame in memory yet.")
            return
        if not self.current_draw_detections:
            QtWidgets.QMessageBox.information(self, "Save", "No cassava to save.")
            return

        ts = datetime.now().isoformat(timespec="seconds")
        saved = 0
        for i, det in enumerate(self.current_draw_detections, 1):
            x, y, w, h = det["bbox"]
            H, W = self.last_frame.shape[:2]
            x, y, w, h = clamp_box((x, y, w, h), W, H)
            crop = self.last_frame[y:y+h, x:x+w]
            fname = f"{self.variety}_{self.plot}_{ts.replace(':','-')}_{i}.jpg"
            fpath = os.path.join(self.images_dir, fname)
            cv2.imwrite(fpath, crop)
            with open(self.csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    ts,
                    round(det.get("length_cm", 0.0), 3),
                    round(det.get("thickness_cm", 0.0), 3),
                    0.0, 0.0,
                    det.get("shape", "Unknown"),
                    det.get("color", "Unknown"),
                    round(det.get("conf_score", 0.0), 4),
                    round(det.get("ae_error", 0.0), 6),
                    fpath
                ])
            saved += 1
            self.saved_count += 1
        self.lbl_status.setText(f"💾 Saved {saved} cassavas. Total {self.saved_count}")

    def open_volume_window(self):
        if not self.current_draw_detections:
            QtWidgets.QMessageBox.information(self, "Volume", "No cassava detected to measure.")
            return
        dlg = VolumeWindow(self.current_draw_detections, self.last_frame, self.focal_length, self)
        dlg.exec_()

    def toggle_pause(self):
        if not self.paused:
            self.paused = True
            self.timer.stop()
            self.lbl_status.setText("⏸️ Paused")
            self.btn_pause.setText("Resume")
        else:
            self.paused = False
            self.timer.start(30)
            self.lbl_status.setText("▶️ Running…")
            self.btn_pause.setText("Pause")

    def closeEvent(self, e):
        if self.cap:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        super().closeEvent(e)


# ==========================================================
#               ENTRY POINT
# ==========================================================
def main():
    app = QtWidgets.QApplication(sys.argv)

    cal = CalibrationDialog()
    cal.exec_()
    focal_length = cal.focal_length
    if focal_length is None:
        QtWidgets.QMessageBox.critical(None, "Calibration", "Calibration not completed.")
        sys.exit(1)

    vp = VarietyPlotDialog()
    if vp.exec_() != QtWidgets.QDialog.Accepted or not vp.variety or not vp.plot:
        sys.exit(0)

    csv_path = os.path.join(RUNS_DIR, vp.variety, vp.plot, "measurements.csv")
    start_id = get_last_cassava_id(csv_path) + 1  # continue from last
    win = CassavaApp(focal_length=focal_length, variety=vp.variety, plot=vp.plot, start_id=start_id)

    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
