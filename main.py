from pathlib import Path
import sys
import argparse
from time import perf_counter
import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Local webcam face detection")
    parser.add_argument("--scale", type=float, default=0.75, help="Detection image scale (0.25 to 1)")
    parser.add_argument("--neighbors", type=int, default=4, help="Higher values reduce false positives")
    parser.add_argument("--min-size", type=int, default=40, help="Minimum face size in original pixels")
    parser.add_argument("--equalize", action="store_true", help="Normalize grayscale contrast")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("camera index must be nonnegative")
    if not 0.25 <= args.scale <= 1 or not 1 <= args.neighbors <= 20 or not 20 <= args.min_size <= 1000:
        parser.error("scale must be 0.25–1, neighbors 1–20, min-size 20–1000")
    return args


def main():
    args = parse_args()
    model = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"
    camera = None
    try:
        if not model.is_file():
            raise RuntimeError(f"Model not found: {model}")
        detector = cv2.CascadeClassifier(str(model))
        if detector.empty():
            raise RuntimeError("Invalid face detection model.")
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            raise RuntimeError("Cannot open webcam. Check permissions and connections.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        fps = 0.0
        previous = perf_counter()
        while True:
            success, frame = camera.read()
            if not success or frame is None or frame.size == 0:
                raise RuntimeError("Cannot read webcam frame.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            small = cv2.resize(gray, (max(1, round(width * args.scale)), max(1, round(height * args.scale))), interpolation=cv2.INTER_AREA) if args.scale < 1 else gray
            if args.equalize:
                small = cv2.equalizeHist(small)
            sy, sx = height / small.shape[0], width / small.shape[1]
            minimum = (max(1, round(args.min_size / sx)), max(1, round(args.min_size / sy)))
            faces = detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=args.neighbors, minSize=minimum)
            for x, y, w, h in faces:
                cv2.rectangle(frame, (round(x*sx), round(y*sy)), (round((x+w)*sx), round((y+h)*sy)), (0, 255, 0), 2)
            now = perf_counter()
            instant = 1 / max(now - previous, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            previous = now
            cv2.putText(frame, f"FPS: {fps:.1f} | Faces: {len(faces)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Face detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return 0
            if cv2.getWindowProperty("Face detection", cv2.WND_PROP_VISIBLE) < 1:
                return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    sys.exit(main())
