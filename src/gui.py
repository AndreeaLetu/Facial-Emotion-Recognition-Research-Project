"""Graphical interface: recognize facial emotions in a photo or live from the webcam.

Run from the project root:
    python src/gui.py

Buttons:
    Open photo    choose a .jpg/.png image; every face gets a box and an emotion
    Start camera  live video from the webcam, analyzed continuously
    Stop camera   stops the video
    Save image    saves what is on screen to demo/gui_<date>.png

The model can be the final ensemble of 4 CNNs (most accurate) or the single
custom CNN (about 4 times faster, smoother on the webcam).
Faces are found with MTCNN and classified with flip TTA, as in demo.py.
"""

import argparse
import os
import queue
import threading
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from data import EMOTIONS
from demo import THRESHOLD, classify, crop_face, detect_faces
from runs import load_trained_model

# The four trained custom CNNs; together they form the final ensemble.
# The first one is also used alone in "single model" mode.
RUNS = [
    "experiments/custom_20261217-1330",
    "experiments/custom_ls0.1_20261217-1631",
    "experiments/custom_mtcnn_20261219-1422",
    "experiments/custom_cw_20261221-1839",
]
OUTPUT_DIR = Path("demo")
CAMERA_INDEX = 0           # 0 = the laptop's built-in webcam
VIEW_W, VIEW_H = 720, 540  # size of the image area in the window
BAR_COLOR = "#4a7fd4"
TOP_COLOR = "#2e9e4f"
BAR_LEFT = 90      # x where the bars start (room for the emotion names)
BAR_WIDTH = 200    # length of a 100% bar, in pixels


# ---------------------------------------------------------------------------
# Model logic (no interface code here)
# ---------------------------------------------------------------------------

def predict(models, faces):
    """Average the TTA probabilities of one or more models for a list of 48x48 faces."""
    return np.mean([classify(m, faces) for m in models], axis=0)


def analyze(frame, models):
    """Find the faces in a BGR frame and classify them -> (boxes, probabilities)."""
    boxes = detect_faces(frame)
    if not boxes:
        return [], None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return boxes, predict(models, [crop_face(gray, b) for b in boxes])


def draw(frame, boxes, probs):
    """Draw a box and the predicted emotion over every face (in place)."""
    if probs is None:
        return
    for (x, y, w, h), p in zip(boxes, probs):
        confidence = p.max()
        sure = confidence >= THRESHOLD
        label = f"{EMOTIONS[p.argmax()]} {percent(confidence)}" + ("" if sure else " ?")
        color = (0, 200, 0) if sure else (0, 200, 255)  # green if sure, orange if not
        thickness = max(2, frame.shape[1] // 400)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 250), color, thickness)


def percent(p):
    """0.994 -> '99.4%'; values below 0.1% -> '<0.1%' (softmax is never exactly 0)."""
    return "<0.1%" if p < 0.001 else f"{p:.1%}"


def largest_face(boxes):
    """Index of the largest face (the one whose probabilities are shown)."""
    return int(np.argmax([w * h for _, _, w, h in boxes]))


def read_image(path):
    """Read an image; works with non-ASCII paths on Windows, unlike cv2.imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

class EmotionApp:
    def __init__(self, root, runs):
        self.root = root
        self.runs = runs
        self.models = None
        self.camera = None
        self.camera_on = False
        self.busy = False               # a frame is being analyzed in the background
        self.last_result = ([], None)   # latest boxes and probabilities on the webcam
        self.current_image = None       # what is on screen, for "Save image"
        self.results = queue.Queue()    # results coming back from background threads

        root.title("Facial Emotion Recognition")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build_widgets()
        self.set_buttons(False)
        self.status.set("Loading the models...")
        self.in_background(self.load_models, self.on_models_loaded)
        self.poll_results()

    # ----- layout -----
    def build_widgets(self):
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(side=tk.TOP, fill=tk.X)
        self.btn_photo = ttk.Button(bar, text="Open photo", command=self.open_photo)
        self.btn_start = ttk.Button(bar, text="Start camera", command=self.start_camera)
        self.btn_stop = ttk.Button(bar, text="Stop camera", command=self.stop_camera)
        self.btn_save = ttk.Button(bar, text="Save image", command=self.save_image)
        for b in (self.btn_photo, self.btn_start, self.btn_stop, self.btn_save):
            b.pack(side=tk.LEFT, padx=4)

        self.mode = tk.StringVar(value="ensemble")
        ttk.Label(bar, text="   Model:").pack(side=tk.LEFT)
        ttk.Radiobutton(bar, text="Ensemble of 4 (most accurate)", value="ensemble",
                        variable=self.mode).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(bar, text="Single CNN (faster)", value="single",
                        variable=self.mode).pack(side=tk.LEFT, padx=4)

        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.view = tk.Label(body, bg="#202020", width=VIEW_W, height=VIEW_H)
        self.view.pack(side=tk.LEFT)

        side = ttk.Frame(body, padding=(12, 0, 0, 0))
        side.pack(side=tk.LEFT, fill=tk.Y)
        self.emotion_text = tk.StringVar(value="-")
        ttk.Label(side, text="Predicted emotion (largest face)").pack(anchor=tk.W)
        ttk.Label(side, textvariable=self.emotion_text,
                  font=("Segoe UI", 22, "bold")).pack(anchor=tk.W, pady=(2, 10))
        self.bars = tk.Canvas(side, width=BAR_LEFT + BAR_WIDTH + 70, height=7 * 34,
                              highlightthickness=0)
        self.bars.pack(anchor=tk.W)
        self.draw_bars(None)

        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN,
                  anchor=tk.W, padding=4).pack(side=tk.BOTTOM, fill=tk.X)
        self.show_blank()

    def set_buttons(self, ready):
        state = tk.NORMAL if ready else tk.DISABLED
        for b in (self.btn_photo, self.btn_start, self.btn_save):
            b.configure(state=state)
        self.btn_stop.configure(state=tk.NORMAL if self.camera_on else tk.DISABLED)

    def show_blank(self):
        blank = np.full((VIEW_H, VIEW_W, 3), 32, dtype=np.uint8)
        self.show(blank, keep=False)

    def show(self, frame, keep=True):
        """Display a BGR frame, scaled to fit the image area."""
        h, w = frame.shape[:2]
        scale = min(VIEW_W / w, VIEW_H / h)
        resized = cv2.resize(frame, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        self.view.configure(image=image, width=VIEW_W, height=VIEW_H)
        self.view.image = image  # keep a reference, or Tk shows nothing
        if keep:
            self.current_image = frame

    def draw_bars(self, probs):
        """One row per emotion: name | bar | percentage; the most probable in green.

        The canvas is cleared first, so every redraw replaces the previous one
        (otherwise old and new numbers are drawn on top of each other).
        """
        c = self.bars
        c.delete("all")
        top = None if probs is None else int(probs.argmax())
        for i, emotion in enumerate(EMOTIONS):
            y = i * 34 + 6
            p = None if probs is None else float(probs[i])
            bold = ("Segoe UI", 11, "bold") if i == top else ("Segoe UI", 11)
            c.create_text(0, y + 10, text=emotion, anchor=tk.W, font=bold)
            c.create_rectangle(BAR_LEFT, y, BAR_LEFT + BAR_WIDTH, y + 20,
                               outline="#cccccc", fill="#ffffff")
            if p:
                c.create_rectangle(BAR_LEFT, y, BAR_LEFT + max(1, BAR_WIDTH * p), y + 20,
                                   width=0, fill=TOP_COLOR if i == top else BAR_COLOR)
            c.create_text(BAR_LEFT + BAR_WIDTH + 8, y + 10, anchor=tk.W, font=bold,
                          text="-" if p is None else percent(p))

    def show_probs(self, boxes, probs):
        if probs is None:
            self.emotion_text.set("no face found")
            self.draw_bars(None)
            return
        p = probs[largest_face(boxes)]
        sure = p.max() >= THRESHOLD
        self.emotion_text.set(f"{EMOTIONS[p.argmax()]} {percent(p.max())}" + ("" if sure else " ?"))
        self.draw_bars(p)

    # ----- background work -----
    def in_background(self, work, done, *args):
        """Run work(*args) in a thread; done(result) is then called in the interface."""
        def run():
            try:
                self.results.put((done, work(*args), None))
            except Exception as error:  # shown in a message box
                self.results.put((done, None, error))
        threading.Thread(target=run, daemon=True).start()

    def poll_results(self):
        """Tk may only be used from the main thread, so results are collected here."""
        while not self.results.empty():
            done, result, error = self.results.get()
            if error is not None:
                self.busy = False
                self.set_buttons(self.models is not None)
                messagebox.showerror("Error", str(error))
                self.status.set(f"Error: {error}")
            else:
                done(result)
        self.root.after(20, self.poll_results)

    def active_models(self):
        return self.models if self.mode.get() == "ensemble" else self.models[:1]

    # ----- models -----
    def load_models(self):
        missing = [r for r in self.runs if not (Path(r) / "best_model.keras").exists()]
        if missing:
            raise FileNotFoundError("Run folders not found (run from the project root):\n"
                                    + "\n".join(missing))
        return [load_trained_model(Path(r)) for r in self.runs]

    def on_models_loaded(self, models):
        self.models = models
        self.set_buttons(True)
        self.status.set(f"{len(models)} models loaded. Open a photo or start the camera.")

    # ----- photo -----
    def open_photo(self):
        path = filedialog.askopenfilename(
            title="Choose a photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if not path:
            return
        self.stop_camera()
        frame = read_image(path)
        if frame is None:
            messagebox.showerror("Error", f"Could not read the image:\n{path}")
            return
        self.show(frame)
        self.status.set(f"Analyzing {Path(path).name}...")
        self.set_buttons(False)
        self.in_background(self.analyze_photo, self.on_photo_done, frame, self.active_models())

    @staticmethod
    def analyze_photo(frame, models):
        start = time.time()
        boxes, probs = analyze(frame, models)
        result = frame.copy()
        draw(result, boxes, probs)
        return result, boxes, probs, time.time() - start

    def on_photo_done(self, result):
        frame, boxes, probs, seconds = result
        self.show(frame)
        self.show_probs(boxes, probs)
        self.set_buttons(True)
        self.status.set(f"{len(boxes)} face(s) found in {seconds:.1f} s.")

    # ----- webcam -----
    def start_camera(self):
        if self.camera_on:
            return
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DirectShow opens faster on Windows
        self.camera = cv2.VideoCapture(CAMERA_INDEX, backend)
        if not self.camera.isOpened():
            messagebox.showerror("Error", "Could not open the webcam.")
            self.camera = None
            return
        self.camera_on = True
        self.busy = False
        self.last_result = ([], None)
        self.set_buttons(True)
        self.btn_photo.configure(state=tk.NORMAL)
        self.status.set("Camera on.")
        self.camera_loop()

    def camera_loop(self):
        """Show every frame; analyze a new frame whenever the previous analysis is done."""
        if not self.camera_on:
            return
        ok, frame = self.camera.read()
        if ok:
            frame = cv2.flip(frame, 1)  # mirror view, like a selfie camera
            if not self.busy:
                self.busy = True
                self.in_background(self.analyze_frame, self.on_frame_done,
                                   frame.copy(), self.active_models())
            shown = frame.copy()
            draw(shown, *self.last_result)  # latest result over the current frame
            self.show(shown)
        self.root.after(15, self.camera_loop)

    @staticmethod
    def analyze_frame(frame, models):
        start = time.time()
        boxes, probs = analyze(frame, models)
        return boxes, probs, time.time() - start

    def on_frame_done(self, result):
        boxes, probs, seconds = result
        self.busy = False
        if not self.camera_on:
            return
        self.last_result = (boxes, probs)
        self.show_probs(boxes, probs)
        self.status.set(f"Camera on. {len(boxes)} face(s); one analysis takes "
                        f"{seconds * 1000:.0f} ms ({1 / max(seconds, 1e-3):.1f} per second).")

    def stop_camera(self):
        if not self.camera_on:
            return
        self.camera_on = False
        self.camera.release()
        self.camera = None
        self.set_buttons(self.models is not None)
        self.status.set("Camera stopped.")

    # ----- other -----
    def save_image(self):
        if self.current_image is None:
            messagebox.showinfo("Save image", "Nothing to save yet.")
            return
        OUTPUT_DIR.mkdir(exist_ok=True)
        path = OUTPUT_DIR / f"gui_{time.strftime('%Y%m%d-%H%M%S')}.png"
        cv2.imwrite(str(path), self.current_image)
        self.status.set(f"Saved {path}")

    def close(self):
        self.camera_on = False
        if self.camera is not None:
            self.camera.release()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Emotion recognition interface.")
    parser.add_argument("--runs", nargs="+", default=RUNS,
                        help="run folders to load (default: the four final models)")
    args = parser.parse_args()

    root = tk.Tk()
    EmotionApp(root, args.runs)
    root.mainloop()


if __name__ == "__main__":
    main()