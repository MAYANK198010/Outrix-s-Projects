# Outrix Face Detection

Local webcam face detection with Python and OpenCV. Detects face locations, not identities. Frames are not uploaded or automatically saved. Desktop snapshots require an explicit save action.

## Setup

Use Python 3.10 or newer with a graphical desktop and webcam.

```sh
python -m pip install -r requirements.txt
python main.py
```

Press q to exit. If the camera cannot open, check permissions and close other applications using it. Keep the XML model alongside main.py.

## Performance controls

The default detection scale is 0.75; use 1 for full resolution or 0.5 for faster processing at potentially lower accuracy. The FPS overlay reports smoothed processing-loop throughput, not guaranteed camera FPS.

```sh
python main.py --scale 0.5 --neighbors 5 --min-size 50 --equalize
python main.py --help
```

Higher neighbors reduces false positives but may miss faces. Contrast equalization is optional. The CLI performs no identity recognition or frame storage.

## Desktop interface

Run `python desktop.py` to select a camera, configure detection, or open a local image. Tkinter is required (on some Linux distributions install python3-tk). The desktop has an integrated preview, Start/Stop controls, optional box smoothing, aggregate session statistics and manual Save snapshot. Statistics reset on camera start and are not persisted. Images remain local; save only images you have permission to capture. Use `python main.py --camera 1` for an alternate camera.

## Development and Windows build

Run `python -m pip install -r requirements-dev.txt` and `python -m pytest -q`. CI tests on Windows and Linux and builds a Windows folder distribution after tests pass. Download the Outrix-Windows artifact from a successful Actions run, extract the entire folder and launch Outrix-Face-Detection.exe. Keep bundled files together. Physical webcam and packaged GUI tests are required before a stable release.
