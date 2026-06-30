import time
from collections import deque

# Face Mesh eye landmark indices (same in both old and new API)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD     = 0.25
EAR_CONSEC_FRAMES = 2
DROWSY_SECONDS    = 2.0
LOW_BLINK_RATE    = 10


def _ear(landmarks, indices, fw, fh):
    pts = [(landmarks[i].x * fw, landmarks[i].y * fh) for i in indices]
    v1 = abs(pts[1][1] - pts[5][1])
    v2 = abs(pts[2][1] - pts[4][1])
    h  = abs(pts[0][0] - pts[3][0])
    return (v1 + v2) / (2.0 * h) if h else 0.0


class BlinkTracker:
    def __init__(self):
        self.blink_times      = deque(maxlen=200)
        self.closed_frames    = 0
        self.eye_closed_since = None
        self.total_blinks     = 0

    def update(self, face_landmarks, fw: int, fh: int) -> dict:
        if face_landmarks is None:
            return {"blinks_per_min": 0, "drowsy": False, "eye_strain": False,
                    "total_blinks": self.total_blinks, "status": "no_face", "message": ""}

        # Support both old (landmark list) and new API (NormalizedLandmark list)
        lms = face_landmarks

        ear  = (_ear(lms, LEFT_EYE, fw, fh) + _ear(lms, RIGHT_EYE, fw, fh)) / 2.0
        now  = time.time()

        blink_detected = False
        drowsy         = False

        if ear < EAR_THRESHOLD:
            self.closed_frames += 1
            if self.eye_closed_since is None:
                self.eye_closed_since = now
            if now - self.eye_closed_since >= DROWSY_SECONDS:
                drowsy = True
        else:
            if self.closed_frames >= EAR_CONSEC_FRAMES:
                blink_detected = True
                self.total_blinks += 1
                self.blink_times.append(now)
            self.closed_frames    = 0
            self.eye_closed_since = None

        bpm        = len([t for t in self.blink_times if t > now - 60])
        uptime     = now - (self.blink_times[0] if self.blink_times else now)
        eye_strain = uptime > 30 and bpm < LOW_BLINK_RATE

        if drowsy:
            status, message = "drowsy", "😴 You look drowsy! Take a break."
        elif eye_strain:
            status, message = "strain", f"👁️ Low blink rate ({bpm}/min). Remember to blink!"
        else:
            status, message = "normal", ""

        return {
            "ear":            round(ear, 3),
            "blinks_per_min": bpm,
            "total_blinks":   self.total_blinks,
            "blink_detected": blink_detected,
            "drowsy":         drowsy,
            "eye_strain":     eye_strain,
            "status":         status,
            "message":        message,
        }