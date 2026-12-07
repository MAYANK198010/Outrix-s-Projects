"""Local desktop controls for face detection."""
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2

ROOT = Path(__file__).resolve().parent


def main():
    root = tk.Tk()
    root.title("Outrix Face Detection")
    root.geometry("460x340")
    panel = ttk.Frame(root, padding=20)
    panel.pack(fill="both", expand=True)
    camera = tk.StringVar(value="0")
    scale = tk.DoubleVar(value=0.75)
    neighbors = tk.IntVar(value=4)
    status = tk.StringVar(value="Ready")
    process = None
    ttk.Label(panel, text="Outrix Face Detection", font=("TkDefaultFont", 18)).pack(pady=8)
    ttk.Label(panel, text="Camera index").pack()
    ttk.Entry(panel, textvariable=camera).pack()
    ttk.Label(panel, text="Detection resolution").pack()
    ttk.Scale(panel, from_=0.25, to=1, variable=scale).pack(fill="x")
    ttk.Label(panel, text="Detection strictness").pack()
    ttk.Spinbox(panel, from_=1, to=20, textvariable=neighbors).pack()

    def poll():
        nonlocal process
        if process is not None and process.poll() is not None:
            status.set(f"Camera stopped (exit {process.returncode})")
            process = None
        root.after(250, poll)

    def start():
        nonlocal process
        if process is not None:
            return
        try:
            index, strictness = int(camera.get()), neighbors.get()
            if index < 0 or not 1 <= strictness <= 20:
                raise ValueError("Invalid camera or strictness")
            launcher = [sys.executable, "--camera-worker"] if getattr(sys, "frozen", False) else [sys.executable, str(ROOT / "main.py")]
            process = subprocess.Popen(launcher + [ "--camera", str(index), "--scale", str(scale.get()), "--neighbors", str(strictness)])
            status.set("Camera running; press Q in video window to stop")
        except (ValueError, tk.TclError, OSError) as exc:
            messagebox.showerror("Cannot start", str(exc))

    def image():
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        try:
            frame = cv2.imread(path)
            if frame is None:
                raise ValueError("Cannot read image")
            detector = cv2.CascadeClassifier(str(ROOT / "haarcascade_frontalface_default.xml"))
            if detector.empty():
                raise ValueError("Cannot load model")
            faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, neighbors.get())
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            status.set(f"Image faces: {len(faces)}")
            cv2.imshow("Image result", frame)
            cv2.waitKey(1)
        except (ValueError, cv2.error, tk.TclError) as exc:
            messagebox.showerror("Image error", str(exc))

    def close():
        if process is not None and process.poll() is None:
            messagebox.showinfo("Camera running", "Press Q in the camera window before closing.")
            return
        cv2.destroyAllWindows()
        root.destroy()

    def pump():
        cv2.waitKey(1)
        root.after(40, pump)

    ttk.Button(panel, text="Start camera", command=start).pack(pady=4)
    ttk.Button(panel, text="Open image", command=image).pack(pady=4)
    ttk.Label(panel, textvariable=status, wraplength=400).pack()
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(250, poll)
    root.after(40, pump)
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--camera-worker":
        del sys.argv[1]
        from main import main as camera_main
        sys.exit(camera_main())
    main()
