import cv2
import threading
import time


class MotionCamera:
    def __init__(self, src=0, min_contour_area=1000):
        self.src = src
        self.min_contour_area = min_contour_area
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None
        self.detection_enabled = False
        self.model_loaded = False

    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        if not self.cap.isOpened():
            self.running = False
            return

        ret, frame1 = self.cap.read()
        if not ret:
            self.running = False
            return

        ret, frame2 = self.cap.read()
        if not ret:
            self.running = False
            return

        while self.running and self.cap.isOpened():
            try:
                diff = cv2.absdiff(frame1, frame2)
                gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

                # Draw motion detection rectangles
                for contour in contours:
                    if cv2.contourArea(contour) < self.min_contour_area:
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)

                with self.lock:
                    self.frame = frame1.copy()

                frame1 = frame2
                ret, frame2 = self.cap.read()

                if not ret:
                    break

                time.sleep(0.03)
            except Exception as e:
                print(f"Error in motion detection: {e}")
                break

        self.running = False

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap and self.cap.isOpened():
            self.cap.release()

    def toggle_detection(self):
        self.detection_enabled = not self.detection_enabled
        return self.detection_enabled
