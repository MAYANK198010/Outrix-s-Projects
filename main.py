from pathlib import Path
import sys
import cv2


def main():
    model = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"
    camera = None
    try:
        if not model.is_file():
            raise RuntimeError(f"Model not found: {model}")
        detector = cv2.CascadeClassifier(str(model))
        if detector.empty():
            raise RuntimeError("Invalid face detection model.")
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            raise RuntimeError("Cannot open webcam. Check permissions and connections.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        while True:
            success, frame = camera.read()
            if not success or frame is None or frame.size == 0:
                raise RuntimeError("Cannot read webcam frame.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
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
