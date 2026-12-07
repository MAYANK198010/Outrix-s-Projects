"""Local, user-controlled face detection desktop application."""
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from session import Session, smooth_boxes

ROOT = Path(__file__).resolve().parent

def main():
    root = tk.Tk()
    root.title("Outrix Face Detection")
    root.geometry("850x740")
    panel = ttk.Frame(root, padding=12)
    panel.pack(fill="both", expand=True)
    index = tk.StringVar(value="0")
    scale = tk.DoubleVar(value=.75)
    strict = tk.IntVar(value=4)
    status = tk.StringVar(value="Ready")
    stats = tk.StringVar(value="No camera session")
    stabilize = tk.BooleanVar(value=True)
    camera = None
    job = None
    frame = None
    previous = []
    session = Session()
    detector = cv2.CascadeClassifier(str(ROOT / "haarcascade_frontalface_default.xml"))
    controls = ttk.Frame(panel)
    controls.pack(fill="x")
    ttk.Label(controls, text="Camera").pack(side="left")
    ttk.Entry(controls, textvariable=index, width=4).pack(side="left")
    ttk.Label(controls, text="Scale").pack(side="left", padx=6)
    ttk.Scale(controls, from_=.25, to=1, variable=scale).pack(side="left")
    ttk.Label(controls, text="Strictness").pack(side="left", padx=6)
    ttk.Spinbox(controls, from_=1, to=20, textvariable=strict, width=4).pack(side="left")
    ttk.Checkbutton(controls, text="Smooth boxes", variable=stabilize).pack(side="left")
    preview = ttk.Label(panel, text="Camera off", anchor="center")
    preview.pack(fill="both", expand=True)
    buttons = ttk.Frame(panel)
    buttons.pack(fill="x")
    ttk.Label(panel, textvariable=status).pack()
    ttk.Label(panel, textvariable=stats).pack()

    def detect(source, old):
        if detector.empty():
            raise ValueError("Cannot load detection model")
        n = strict.get()
        if not 1 <= n <= 20:
            raise ValueError("Strictness must be 1–20")
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        factor = scale.get()
        small = cv2.resize(gray, (max(1, round(w*factor)), max(1, round(h*factor))), interpolation=cv2.INTER_AREA)
        sx, sy = w/small.shape[1], h/small.shape[0]
        raw = detector.detectMultiScale(small, 1.1, n, minSize=(max(1, round(40/sx)), max(1, round(40/sy))))
        boxes = [(round(x*sx), round(y*sy), round(a*sx), round(b*sy)) for x,y,a,b in raw]
        boxes = smooth_boxes(old, boxes) if stabilize.get() else boxes
        result = source.copy()
        for x,y,a,b in boxes:
            cv2.rectangle(result, (x,y), (x+a,y+b), (0,255,0), 2)
        return result, boxes

    def show(result):
        h,w = result.shape[:2]
        ratio = min(720/w, 500/h, 1)
        rgb = cv2.cvtColor(cv2.resize(result, (max(1,round(w*ratio)),max(1,round(h*ratio)))), cv2.COLOR_BGR2RGB)
        h,w = rgb.shape[:2]
        photo = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode()+rgb.tobytes(), format="PPM")
        preview.configure(image=photo, text="")
        preview.image = photo

    def update_stats():
        stats.set(f"Frames: {session.frames} | Current: {session.current} | Peak: {session.peak} | Average faces: {session.average:.1f} | FPS: {session.fps:.1f}")

    def stop():
        nonlocal camera, job, previous, frame
        if job is not None:
            root.after_cancel(job)
            job = None
        if camera is not None:
            camera.release()
            camera = None
        previous = []
        frame = None
        preview.configure(image="", text="Camera off")
        preview.image = None
        status.set("Stopped; session summary retained")
        start_button.configure(state="normal")
        stop_button.configure(state="disabled")
        save_button.configure(state="disabled")

    def tick():
        nonlocal job, frame, previous
        job = None
        if camera is None:
            return
        try:
            ok, source = camera.read()
            if not ok or source is None:
                raise ValueError("Cannot read camera")
            frame, previous = detect(source, previous)
            session.add(len(previous), perf_counter())
            show(frame)
            update_stats()
            save_button.configure(state="normal")
            job = root.after(15, tick)
        except (ValueError, cv2.error, tk.TclError) as exc:
            stop()
            status.set(str(exc))

    def start():
        nonlocal camera, session
        if camera is not None:
            return
        try:
            device = int(index.get())
            if device < 0 or detector.empty():
                raise ValueError("Invalid camera index or detection model")
            camera = cv2.VideoCapture(device)
            if not camera.isOpened():
                raise ValueError("Cannot open camera")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            session = Session(perf_counter())
            update_stats()
            start_button.configure(state="disabled")
            stop_button.configure(state="normal")
            status.set("Camera running locally")
            tick()
        except (ValueError, cv2.error, tk.TclError) as exc:
            stop()
            status.set(str(exc))

    def image():
        nonlocal frame
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        stop()
        try:
            source = cv2.imread(path)
            if source is None:
                raise ValueError("Cannot read image")
            frame, boxes = detect(source, [])
            show(frame)
            status.set(f"Image faces: {len(boxes)}")
            save_button.configure(state="normal")
        except (ValueError, cv2.error, tk.TclError) as exc:
            status.set(str(exc))

    def snapshot():
        if frame is None:
            return
        saved = frame.copy()
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            try:
                if not cv2.imwrite(path, saved):
                    raise ValueError("Cannot write image")
                status.set("Snapshot saved locally")
            except (ValueError, cv2.error) as exc:
                messagebox.showerror("Save error", str(exc))

    def close():
        stop()
        root.destroy()

    start_button = ttk.Button(buttons, text="Start camera", command=start)
    stop_button = ttk.Button(buttons, text="Stop camera", command=stop, state="disabled")
    save_button = ttk.Button(buttons, text="Save snapshot", command=snapshot, state="disabled")
    for button in (start_button, stop_button, ttk.Button(buttons, text="Open image", command=image), save_button):
        button.pack(side="left", padx=4)
    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()

if __name__ == "__main__":
    main()
