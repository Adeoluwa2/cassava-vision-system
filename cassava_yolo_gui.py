import sys, os, csv, json, time
from datetime import datetime
from collections import defaultdict, deque, OrderedDict

import numpy as np
import cv2
from keras.models import load_model
from PyQt5 import QtCore, QtGui, QtWidgets

# ---- NEW: YOLOv8 ----
from ultralytics import YOLO

# ==========================
#    LIGHT CPU TRACKER
# ==========================
class CentroidTracker:
    def __init__(self, maxDisappeared=30):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + w / 2.0)
            cY = int(y + h / 2.0)
            inputCentroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                self.register(inputCentroids[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())
            D = np.linalg.norm(np.array(objectCentroids)[:, np.newaxis] - inputCentroids, axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows, usedCols = set(), set()
            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col])

        return self.objects


# ==========================
#        CONSTANTS
# ==========================
# ---- Replace with your trained YOLOv8 model for cassava (recommended)
YOLO_MODEL_PATH = "yolov8n.pt"  # e.g., "cassava_yolov8n.pt"

# If you trained on a single "cassava" class, set this to {"cassava"}
# If using coco yolov8n.pt, you might want to allow only certain classes (e.g., nothing) to avoid noise.
ALLOWED_CLASSES = None  # e.g., {"cassava"}

COLOR_MODEL    = "cassava_color_cnn.h5"
AE_MODEL       = "cassava_autoencoder.h5"

COLOR_LABELS     = ["dark_brown", "light_brown", "white", "yellow"]
COLOR_INPUT_SIZE = 229
AE_INPUT_SIZE    = 128

# Higher to prevent weak detections from YOLO
CONF_THRESHOLD   = 0.75

KNOWN_DISTANCE_CM = 44
KNOWN_WIDTH_CM    = 5.8
CALIB_FILE        = "calibration.json"

RUNS_DIR = "cassava_logs"
STABLE_HOLD_TIME = 10.0

# Conveyor direction & zone
CONVEYOR_DIRECTION = "top_bottom"  # "left_right" or "top_bottom"
MEAS_ZONE_X1_RATIO = 0.55
MEAS_ZONE_X2_RATIO = 0.75
MEAS_ZONE_Y1_RATIO = 0.45
MEAS_ZONE_Y2_RATIO = 0.55

# ==========================
#      FILE HELPERS
# ==========================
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
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "length_cm",
                "thickness_cm",
                "volume_cm3",
                "volume_err",
                "shape",
                "color",
                "color_conf",
                "ae_error",
                "frame_image_path"
            ])
        saved_count = 0
    else:
        with open(csv_path, "r") as f:
            saved_count = max(0, sum(1 for _ in f) - 1)

    return images_dir, csv_path, saved_count, cfg_path, config


# ==========================
#   VISION HELPERS
# ==========================
def pixel_to_cm(pixels, focal_length):
    return (pixels * KNOWN_DISTANCE_CM) / max(focal_length or 1e-6, 1e-6)

def estimate_volume(length_cm, thickness_cm, shape="Cylindrical", error_fraction=0.02):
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

def volume_from_profile(mask, rect, focal_length, step_px=3, mode="fast", debug=False):
    (cx, cy), (W_rot, H_rot), angle = rect
    if H_rot > W_rot:
        angle += 90
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    h, w = mask.shape[:2]
    mask_rot = cv2.warpAffine(mask, rot_mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    box = cv2.boxPoints(((cx, cy), (W_rot, H_rot), angle)).astype(np.float32)
    box_rot = cv2.transform(box[None, :, :], rot_mat)[0]
    x_min = max(0, int(np.floor(box_rot[:,0].min())))
    x_max = min(w, int(np.ceil(box_rot[:,0].max())))
    y_min = max(0, int(np.floor(box_rot[:,1].min())))
    y_max = min(h, int(np.ceil(box_rot[:,1].max())))
    mask_crop = mask_rot[y_min:y_max, x_min:x_max]
    if mask_crop.size == 0:
        return 0.0, 0.0, 0.0, {}

    widths_px = []
    row_range = range(mask_crop.shape[0]) if mode == "accurate" else range(0, mask_crop.shape[0], step_px)
    for yy in row_range:
        row = mask_crop[yy, :]
        fg = np.where(row > 0)[0]
        if fg.size == 0:
            widths_px.append(0)
        else:
            runs = np.split(fg, np.where(np.diff(fg) != 1)[0] + 1)
            longest = max((r[-1] - r[0] + 1) for r in runs)
            widths_px.append(longest)

    if len(widths_px) < 2:
        return 0.0, 0.0, 0.0, {}

    widths_cm = [pixel_to_cm(wp, focal_length) for wp in widths_px]
    radii = [w * 0.5 for w in widths_cm]
    delta_l_cm = pixel_to_cm(1 if mode == "accurate" else step_px, focal_length)

    V = 0.0
    partials = []
    for i in range(len(radii) - 1):
        r1, r2 = radii[i], radii[i+1]
        dV = (np.pi * delta_l_cm / 3.0) * (r1*r1 + r1*r2 + r2*r2)
        V += dV
        partials.append((i, r1, r2, dV))

    true_length_cm = pixel_to_cm(max(W_rot, H_rot), focal_length)
    mean_thickness_cm = pixel_to_cm(min(W_rot, H_rot), focal_length)
    debug_info = {}
    if debug:
        debug_info = {
            "widths_px": widths_px,
            "widths_cm": widths_cm,
            "radii_cm": radii,
            "delta_l_cm": delta_l_cm,
            "partials": partials,
            "total_volume": V,
            "length_cm": true_length_cm,
            "thickness_cm": mean_thickness_cm
        }
    return float(V), float(true_length_cm), float(mean_thickness_cm), debug_info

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
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    rect = cv2.minAreaRect(largest)
    (cx, cy), (W_rot, H_rot), _ = rect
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


# ==========================
#     CALIBRATION DIALOG
# ==========================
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
            f"Place object of width {KNOWN_WIDTH_CM} cm at {KNOWN_DISTANCE_CM} cm\n"
            f"Use 'Capture' to measure width in pixels."
        )
        v.addWidget(self.lbl_info)

        self.preview = QtWidgets.QLabel("Camera preview will appear here…")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumHeight(400); v.addWidget(self.preview)

        h2 = QtWidgets.QHBoxLayout()
        self.btn_open_cam = QtWidgets.QPushButton("Open Camera")
        self.btn_capture = QtWidgets.QPushButton("Capture")
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_ok = QtWidgets.QPushButton("OK")
        for b in (self.btn_open_cam, self.btn_capture, self.btn_pause):
            h2.addWidget(b)
        h2.addStretch(1); h2.addWidget(self.btn_ok); v.addLayout(h2)

        self.cap = None
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.on_timer)
        self.focal_length = None
        self.last_disp = None
        self.paused = False

        self.btn_use_existing.clicked.connect(self.use_existing)
        self.btn_new.clicked.connect(lambda: QtWidgets.QMessageBox.information(self, "New Calibration",
                                    "Open camera, place the reference object, then click 'Capture'."))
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
        QtWidgets.QMessageBox.information(self, "Calibration",
                                          f"Captured width {px_width:.1f}px → focal length {self.focal_length:.2f}")

    def toggle_pause(self):
        if not self.paused:
            self.paused = True; self.timer.stop(); self.btn_pause.setText("Resume")
        else:
            self.paused = False; self.timer.start(30); self.btn_pause.setText("Pause")

    def accept(self):
        if self.focal_length is None:
            QtWidgets.QMessageBox.warning(self, "Calibration", "Choose existing or perform new calibration first.")
            return
        self.close()

    def closeEvent(self, e):
        if self.timer.isActive(): self.timer.stop()
        if self.cap: self.cap.release(); self.cap = None
        super().closeEvent(e)


# ==========================
#  VARIETY/PLOT SELECTION
# ==========================
class VarietyPlotDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Variety & Plot")
        self.resize(500, 220)
        v = QtWidgets.QFormLayout(self)

        ensure_dir(RUNS_DIR)
        self.cmb_variety = QtWidgets.QComboBox(); self.cmb_variety.setEditable(False)
        self.cmb_variety.addItem("— Select existing —")
        for vname in sorted([d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d))]):
            self.cmb_variety.addItem(vname)

        self.txt_new_variety = QtWidgets.QLineEdit(); self.txt_new_variety.setPlaceholderText("Or type a NEW variety (no spaces)")
        self.cmb_plot = QtWidgets.QComboBox(); self.cmb_plot.setEditable(False); self.cmb_plot.addItem("— Select existing —")
        self.txt_new_plot = QtWidgets.QLineEdit(); self.txt_new_plot.setPlaceholderText("Or type NEW plot number (e.g. 1)")
        self.cmb_variety.currentIndexChanged.connect(self.refresh_plots)

        v.addRow("Existing Variety:", self.cmb_variety)
        v.addRow("New Variety:", self.txt_new_variety)
        v.addRow("Existing Plot:", self.cmb_plot)
        v.addRow("New Plot #:", self.txt_new_plot)

        h = QtWidgets.QHBoxLayout()
        self.btn_ok = QtWidgets.QPushButton("OK"); self.btn_cancel = QtWidgets.QPushButton("Cancel")
        h.addStretch(1); h.addWidget(self.btn_cancel); h.addWidget(self.btn_ok); v.addRow(h)
        self.btn_ok.clicked.connect(self.accept); self.btn_cancel.clicked.connect(self.reject)

        self.variety = None; self.plot = None

    def refresh_plots(self):
        self.cmb_plot.blockSignals(True)
        self.cmb_plot.clear(); self.cmb_plot.addItem("— Select existing —")
        variety = self.cmb_variety.currentText().strip()
        if variety and not variety.startswith("—"):
            vdir = os.path.join(RUNS_DIR, variety)
            for p in sorted([d for d in os.listdir(vdir) if os.path.isdir(os.path.join(vdir, d))]):
                self.cmb_plot.addItem(p)
        self.cmb_plot.blockSignals(False)

    def accept(self):
        v_existing = self.cmb_variety.currentText().strip()
        v_new = self.txt_new_variety.text().strip().replace(" ", "_")
        if v_new: variety = v_new
        elif v_existing and not v_existing.startswith("—"): variety = v_existing
        else:
            QtWidgets.QMessageBox.warning(self, "Variety", "Select an existing variety or enter a new one.")
            return

        p_existing = self.cmb_plot.currentText().strip()
        p_new_num = self.txt_new_plot.text().strip()
        if p_new_num:
            if not p_new_num.isdigit():
                QtWidgets.QMessageBox.warning(self, "Plot", "New plot must be a number (e.g. 1, 2, 3)."); return
            plot = f"plot_{int(p_new_num)}"
        elif p_existing and not p_existing.startswith("—"): plot = p_existing
        else:
            QtWidgets.QMessageBox.warning(self, "Plot", "Select an existing plot or enter a new number."); return

        self.variety, self.plot = variety, plot
        ensure_dir(os.path.join(RUNS_DIR, self.variety, self.plot))
        super().accept()


# ==========================
#       VOLUME WINDOW
# ==========================
class VolumeWindow(QtWidgets.QDialog):
    def __init__(self, detections, frame, focal_length, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cassava Volume Measurement")
        self.resize(1000, 700)
        self.detections = detections
        self.frame = frame
        self.focal_length = focal_length

        self.layout = QtWidgets.QVBoxLayout(self)
        self.breakdown_box = QtWidgets.QTextEdit(); self.breakdown_box.setReadOnly(True)
        self.layout.addWidget(self.breakdown_box); self.breakdown_box.hide()
        self.btn_pause = QtWidgets.QPushButton("Pause & Show Breakdown")
        self.btn_pause.clicked.connect(self.toggle_breakdown); self.layout.addWidget(self.btn_pause)

        for i, det in enumerate(self.detections, 1):
            x, y, w, h = det["bbox"]
            roi = frame[y:y+h, x:x+w]
            if w * h < 3000: continue
            shape, mask, rect = classify_shape_and_axes(roi)
            if rect is None: continue
            V, L, T, debug_info = volume_from_profile(mask, rect, focal_length, mode="accurate", debug=True)

            det["length_cm"] = L; det["thickness_cm"] = T
            det["volume_cm3"] = V; det["volume_err"] = 0.02 * V
            det["debug_info"] = debug_info

            row = QtWidgets.QHBoxLayout()
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            qimg = QtGui.QImage(mask_rgb.data, mask_rgb.shape[1], mask_rgb.shape[0],
                                mask_rgb.shape[1]*3, QtGui.QImage.Format_RGB888)
            label = QtWidgets.QLabel()
            label.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(200, 150, QtCore.Qt.KeepAspectRatio))
            row.addWidget(label)
            info = QtWidgets.QLabel(
                f"Cassava {i}: Volume ≈ {V:.1f} cm³ | Length ≈ {L:.1f} cm | Thickness ≈ {T:.1f} cm"
            )
            row.addWidget(info); self.layout.addLayout(row)

        self.btn_save = QtWidgets.QPushButton("Save Volumes to Session")
        self.btn_save.clicked.connect(self.accept); self.layout.addWidget(self.btn_save)

    def toggle_breakdown(self):
        if self.breakdown_box.isVisible():
            self.breakdown_box.hide(); self.btn_pause.setText("Pause & Show Breakdown")
        else:
            breakdown_text = ""
            for i, det in enumerate(self.detections, 1):
                dbg = det.get("debug_info", {})
                if not dbg: continue
                breakdown_text += f"\nCassava {i}:\n"
                breakdown_text += f" Length = {dbg['length_cm']:.2f} cm, Thickness = {dbg['thickness_cm']:.2f} cm\n"
                breakdown_text += f" Step ΔL = {dbg['delta_l_cm']:.2f} cm\n"
                for j, (idx, r1, r2, dV) in enumerate(dbg["partials"], 1):
                    breakdown_text += f"   Slice {j}: r1={r1:.2f}, r2={r2:.2f}, dV={dV:.2f} cm³\n"
                breakdown_text += f" Total Volume = {dbg['total_volume']:.2f} cm³\n"
            self.breakdown_box.setPlainText(breakdown_text)
            self.breakdown_box.show(); self.btn_pause.setText("Hide Breakdown")


# ==========================
#       MAIN DASHBOARD
# ==========================
class CassavaApp(QtWidgets.QMainWindow):
    def __init__(self, focal_length, variety, plot):
        super().__init__()
        self.setWindowTitle("Cassava Detection Dashboard (YOLOv8)")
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

        # ---- NEW: YOLO model
        self.yolo = YOLO(YOLO_MODEL_PATH)

        # your Keras models
        self.color_model = load_model(COLOR_MODEL, compile=False)
        self.autoencoder = load_model(AE_MODEL, compile=False)

        # tracker & flags
        self.tracker = CentroidTracker(maxDisappeared=20)
        self.saved_flags_by_object = {}

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise IOError("❌ Cannot access webcam.")

        self.stable_detections = []
        self.last_update_time = 0
        self.detection_start_time = {}
        self.ae_history = defaultdict(lambda: deque(maxlen=self.config["SMOOTHING_WINDOW"]))
        self.current_draw_detections = []

        self.build_ui()
        self.apply_config_to_ui()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(15)

        self.fps_start = time.time()
        self.frames = 0
        self.fps = 0.0
        self.paused = False

    def build_ui(self):
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        ctrl = QtWidgets.QVBoxLayout(); layout.addLayout(ctrl, 0)

        info = QtWidgets.QGroupBox("Session"); il = QtWidgets.QVBoxLayout(info)
        self.lbl_session = QtWidgets.QLabel(f"Variety: {self.variety} | Plot: {self.plot} | FL: {self.focal_length:.2f}")
        il.addWidget(self.lbl_session); ctrl.addWidget(info)

        config_group = QtWidgets.QGroupBox("Config")
        fl = QtWidgets.QFormLayout(config_group)
        self.spin_thresh = QtWidgets.QDoubleSpinBox(); self.spin_thresh.setRange(0.001, 0.1); self.spin_thresh.setSingleStep(0.001); self.spin_thresh.setDecimals(4)
        self.spin_grace = QtWidgets.QDoubleSpinBox(); self.spin_grace.setRange(0.0, 5.0); self.spin_grace.setSingleStep(0.1)
        self.spin_window = QtWidgets.QSpinBox(); self.spin_window.setRange(1, 20)
        self.spin_thresh.valueChanged.connect(lambda v: self.update_config("AE_THRESHOLD", v))
        self.spin_grace.valueChanged.connect(lambda v: self.update_config("GRACE_PERIOD", v))
        self.spin_window.valueChanged.connect(lambda v: self.update_config("SMOOTHING_WINDOW", int(v)))
        fl.addRow("AE Threshold", self.spin_thresh)
        fl.addRow("Grace Period (s)", self.spin_grace)
        fl.addRow("Smoothing Window", self.spin_window)
        ctrl.addWidget(config_group)

        act = QtWidgets.QGroupBox("Actions"); al = QtWidgets.QVBoxLayout(act)
        self.btn_volume = QtWidgets.QPushButton("Measure Volume"); self.btn_volume.clicked.connect(self.open_volume_window); al.addWidget(self.btn_volume)
        self.btn_save = QtWidgets.QPushButton("Save cassavas in view"); self.btn_save.clicked.connect(self._save); al.addWidget(self.btn_save)
        self.btn_pause = QtWidgets.QPushButton("Pause"); self.btn_pause.clicked.connect(self.toggle_pause); al.addWidget(self.btn_pause)
        self.btn_stop = QtWidgets.QPushButton("Stop"); self.btn_stop.clicked.connect(self.close); al.addWidget(self.btn_stop)
        ctrl.addWidget(act)

        stg = QtWidgets.QGroupBox("Status"); sl = QtWidgets.QVBoxLayout(stg)
        self.lbl_status = QtWidgets.QLabel("Running…")
        self.lbl_counts = QtWidgets.QLabel("Cassavas: 0 | Saved: 0 | FPS: 0.0")
        sl.addWidget(self.lbl_status); sl.addWidget(self.lbl_counts); ctrl.addWidget(stg); ctrl.addStretch(1)

        self.video_label = QtWidgets.QLabel(); self.video_label.setMinimumSize(800, 600)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter); layout.addWidget(self.video_label, 1)

    def apply_config_to_ui(self):
        self.spin_thresh.setValue(self.config.get("AE_THRESHOLD", 0.015))
        self.spin_grace.setValue(self.config.get("GRACE_PERIOD", 1.0))
        self.spin_window.setValue(int(self.config.get("SMOOTHING_WINDOW", 5)))

    def update_config(self, key, value):
        self.config[key] = value
        if key == "SMOOTHING_WINDOW":
            for k in list(self.ae_history.keys()):
                dq = self.ae_history[k]
                dq = deque(dq, maxlen=int(value))
                self.ae_history[k] = dq
        if hasattr(self, "cfg_path") and self.cfg_path:
            with open(self.cfg_path, "w") as f:
                json.dump(self.config, f, indent=2)

    def on_timer(self):
        ret, frame = self.cap.read()
        if not ret:
            self.lbl_status.setText("Camera read failed.")
            return

        # Keep original (calibration-correct) frame for measurement
        H, W = frame.shape[:2]
        frame_out = frame.copy()

        # --- Draw measurement zone immediately (always visible)
        if CONVEYOR_DIRECTION == "left_right":
            zx1 = int(W * MEAS_ZONE_X1_RATIO); zx2 = int(W * MEAS_ZONE_X2_RATIO)
            cv2.line(frame_out, (zx1, 0), (zx1, H), (255, 0, 0), 3)
            cv2.line(frame_out, (zx2, 0), (zx2, H), (255, 0, 0), 3)
        else:
            zy1 = int(H * MEAS_ZONE_Y1_RATIO); zy2 = int(H * MEAS_ZONE_Y2_RATIO)
            cv2.line(frame_out, (0, zy1), (W, zy1), (255, 0, 0), 3)
            cv2.line(frame_out, (0, zy2), (W, zy2), (255, 0, 0), 3)

        # --- Run YOLO on a downscaled copy for speed; scale boxes back
        DET_W, DET_H = 640, 480
        frame_det = cv2.resize(frame, (DET_W, DET_H))
        sx, sy = W / float(DET_W), H / float(DET_H)

        results = self.yolo.predict(source=frame_det, conf=CONF_THRESHOLD, verbose=False)
        boxes_scaled = []
        classIds, confs = [], []

        if results and len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                for b in r.boxes:
                    c = int(b.cls.item()) if b.cls is not None else -1
                    score = float(b.conf.item()) if b.conf is not None else 0.0
                    if ALLOWED_CLASSES is not None:
                        name = r.names.get(c, str(c))
                        if name not in ALLOWED_CLASSES:
                            continue
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    X1, Y1 = int(x1 * sx), int(y1 * sy)
                    X2, Y2 = int(x2 * sx), int(y2 * sy)
                    w, h = X2 - X1, Y2 - Y1
                    # basic sanity filters (kill giant/small boxes)
                    if w * h < 3000:  # too small
                        continue
                    if w > 0.8 * W or h > 0.8 * H:  # too big (phantom)
                        continue
                    boxes_scaled.append((X1, Y1, w, h))
                    classIds.append(c); confs.append(score)

        frame_detections = []
        now = time.time()

        for box in boxes_scaled:
            x, y, w, h = clamp_box(box, W, H)
            roi = frame[y:y+h, x:x+w]

            # AE filter (reject background)
            ae_err = is_cassava_error(roi, self.autoencoder)
            if ae_err is None: ae_err = 1.0
            if ae_err > float(self.config.get("AE_THRESHOLD", 0.015)):
                continue

            # smooth AE history per coarse key
            key_id = (x//20, y//20, w//20, h//20)
            if key_id not in self.detection_start_time:
                self.detection_start_time[key_id] = now
            old = self.ae_history[key_id]
            self.ae_history[key_id] = deque(old, maxlen=int(self.config["SMOOTHING_WINDOW"]))
            self.ae_history[key_id].append(ae_err)
            avg_error = sum(self.ae_history[key_id]) / len(self.ae_history[key_id])

            if (now - self.detection_start_time[key_id]) < float(self.config["GRACE_PERIOD"]):
                ok = True
            else:
                ok = (avg_error < float(self.config["AE_THRESHOLD"]))
            if not ok:
                continue

            shape, mask, rect = classify_shape_and_axes(roi)
            if rect is None:
                continue

            (_, _), (W_rot, H_rot), _ = rect
            long_px, short_px = max(W_rot, H_rot), min(W_rot, H_rot)
            length_cm    = pixel_to_cm(long_px, self.focal_length)
            thickness_cm = pixel_to_cm(short_px, self.focal_length)
            color, conf_score = classify_color(roi, self.color_model)

            det = {
                "length_cm": float(length_cm),
                "thickness_cm": float(thickness_cm),
                "shape": shape,
                "color": color,
                "conf_score": float(conf_score),
                "ae_error": float(ae_err),
                "bbox": (x, y, w, h),
                "rect": rect
            }
            frame_detections.append(det)

        if frame_detections:
            self.stable_detections = frame_detections
            self.last_update_time = now

        # --- TRACK & AUTO-SAVE IN ZONE ---
        objects = self.tracker.update([d["bbox"] for d in frame_detections])

        for objectID, (cX, cY) in objects.items():
            cv2.circle(frame_out, (cX, cY), 4, (0, 0, 255), -1)
            cv2.putText(frame_out, f"ID {objectID}", (cX - 10, cY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            if objectID < len(frame_detections):
                det = frame_detections[objectID]
                inside_zone = (
                    (CONVEYOR_DIRECTION == "left_right" and (int(W*MEAS_ZONE_X1_RATIO) < cX < int(W*MEAS_ZONE_X2_RATIO))) or
                    (CONVEYOR_DIRECTION == "top_bottom" and (int(H*MEAS_ZONE_Y1_RATIO) < cY < int(H*MEAS_ZONE_Y2_RATIO)))
                )
                if inside_zone and not self.saved_flags_by_object.get(objectID, False):
                    ts = datetime.now().isoformat(timespec="seconds")
                    x, y, w, h = det["bbox"]
                    X, Y, Wb, Hb = clamp_box((x, y, w, h), W, H)
                    crop = frame[Y:Y+Hb, X:X+Wb]
                    fname = f"{self.variety}_{self.plot}_{ts.replace(':','-')}_ID{objectID}.jpg"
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
                    self.saved_count += 1
                    self.saved_flags_by_object[objectID] = True
                    self.lbl_status.setText(f"💾 Auto-saved ID {objectID}. Total {self.saved_count}")

        # --- DRAW DETECTIONS (stable for a short hold time)
        if self.stable_detections and (now - self.last_update_time <= STABLE_HOLD_TIME):
            draw_detections = self.stable_detections
        else:
            draw_detections = frame_detections

        for det in draw_detections:
            x, y, w, h = det["bbox"]
            rect = det["rect"]
            box_pts = cv2.boxPoints(rect).astype(int)
            box_pts[:, 0] += x; box_pts[:, 1] += y
            cv2.drawContours(frame_out, [box_pts], 0, (0, 255, 255), 2)
            cv2.putText(frame_out, f"{det['shape']} | {det['color']} ({det['conf_score']:.2f}) AE={det['ae_error']:.3f}",
                        (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame_out, f"L:{det['length_cm']:.1f}cm T:{det['thickness_cm']:.1f}cm",
                        (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # FPS
        self.frames += 1
        if self.frames % 10 == 0:
            now2 = time.time()
            self.fps = 10.0 / (now2 - self.fps_start)
            self.fps_start = now2

        self.lbl_counts.setText(
            f"Cassavas: {len(draw_detections)} | Saved: {self.saved_count} | FPS: {self.fps:.1f}"
        )

        rgb = cv2.cvtColor(frame_out, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch*w, QtGui.QImage.Format.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(),
                                                   QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

        self.current_draw_detections = draw_detections
        self.last_frame = frame

    def _save(self):
        if not hasattr(self, "last_frame") or self.last_frame is None:
            QtWidgets.QMessageBox.warning(self, "Save", "No frame in memory yet."); return
        if not self.current_draw_detections:
            QtWidgets.QMessageBox.information(self, "Save", "No cassava to save."); return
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
            vol = det.get("volume_cm3", 0.0); vol_err = det.get("volume_err", 0.0)
            with open(self.csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    ts,
                    round(det.get("length_cm", 0.0), 3),
                    round(det.get("thickness_cm", 0.0), 3),
                    round(vol, 1),
                    round(vol_err, 1),
                    det.get("shape", "Unknown"),
                    det.get("color", "Unknown"),
                    round(det.get("conf_score", 0.0), 4),
                    round(det.get("ae_error", 0.0), 6),
                    fpath
                ])
            saved += 1; self.saved_count += 1
        self.lbl_status.setText(f"💾 Saved {saved} cassavas. Total {self.saved_count}")

    def open_volume_window(self):
        if not self.current_draw_detections:
            QtWidgets.QMessageBox.information(self, "Volume", "No cassava detected to measure."); return
        dlg = VolumeWindow(self.current_draw_detections, self.last_frame, self.focal_length, self)
        dlg.exec_()

    def toggle_pause(self):
        if not self.paused:
            self.paused = True; self.timer.stop(); self.lbl_status.setText("⏸️ Paused"); self.btn_pause.setText("Resume")
        else:
            self.paused = False; self.timer.start(15); self.lbl_status.setText("▶️ Running…"); self.btn_pause.setText("Pause")

    def closeEvent(self, e):
        if self.cap: self.cap.release(); self.cap = None
        cv2.destroyAllWindows(); super().closeEvent(e)


# ==========================
#            MAIN
# ==========================
def main():
    app = QtWidgets.QApplication(sys.argv)

    cal = CalibrationDialog(); cal.exec_()
    focal_length = cal.focal_length
    if focal_length is None:
        QtWidgets.QMessageBox.critical(None, "Calibration", "Calibration not completed.")
        sys.exit(1)

    vp = VarietyPlotDialog()
    if vp.exec_() != QtWidgets.QDialog.Accepted or not vp.variety or not vp.plot:
        sys.exit(0)

    win = CassavaApp(focal_length=focal_length, variety=vp.variety, plot=vp.plot)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
