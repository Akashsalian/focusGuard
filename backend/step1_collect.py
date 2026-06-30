import cv2
import csv
import mediapipe as mp
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR = Path(__file__).parent.parent / "data" / "dataset"
OUTPUT_CSV  = Path(__file__).parent.parent / "data" / "landmarks.csv"
IMG_EXTS    = {".jpg", ".jpeg", ".png", ".webp"}
LABELS      = ["normal_distance", "too_close"]

# ── MediaPipe (works with both old and new API) ───────────────────────────────
def _make_face_mesh():
    try:
        # New mediapipe API (0.10.30+)
        BaseOptions     = mp.tasks.BaseOptions
        FaceLandmarker  = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode     = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_download_model()),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
        )
        return FaceLandmarker.create_from_options(options), "new"
    except Exception:
        # Fallback to legacy API
        solutions = getattr(mp, "solutions", None)
        if solutions:
            fm = solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
            return fm, "legacy"
        raise RuntimeError("Could not initialize MediaPipe FaceMesh.")


def _download_model():
    """Download the face_landmarker.task model file if not present."""
    import urllib.request
    model_path = Path(__file__).parent / "face_landmarker.task"
    if not model_path.exists():
        print("  Downloading MediaPipe face landmarker model (~5MB)...")
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        )
        urllib.request.urlretrieve(url, model_path)
        print("  Download complete.")
    return str(model_path)


face_mesh, API_MODE = _make_face_mesh()
print(f"  MediaPipe API mode: {API_MODE}")

# ── CSV Header: label + 1404 landmark values (468 × x,y,z) ───────────────────
HEADER = ["label"] + [
    f"{axis}{i}"
    for i in range(478)   # new API has 478 landmarks
    for axis in ("x", "y", "z")
]

def extract_landmarks(img_path: str):
    img = cv2.imread(img_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if API_MODE == "new":
        import mediapipe as mp
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result    = face_mesh.detect(mp_image)
        if not result.face_landmarks:
            return None
        coords = []
        for lm in result.face_landmarks[0]:
            coords.extend([lm.x, lm.y, lm.z])
        return coords
    else:
        results = face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        coords = []
        for lm in results.multi_face_landmarks[0].landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return coords

def main():
    print("\n" + "="*55)
    print("  FocusGuard — Landmark Extraction")
    print("="*55)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        for label in LABELS:
            folder = DATASET_DIR / label
            if not folder.exists():
                print(f"\n  [WARN] Folder missing: {folder}")
                print(f"         Create it and add your photos.")
                continue

            images = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS]
            if not images:
                print(f"\n  [WARN] No images found in: {folder}")
                continue

            print(f"\n  [{label}] — {len(images)} images found")

            for img_path in images:
                coords = extract_landmarks(str(img_path))
                if coords is None:
                    print(f"    SKIP (no face): {img_path.name}")
                    skipped += 1
                    continue
                writer.writerow([label] + coords)
                written += 1
                print(f"    OK: {img_path.name}")

    print("\n" + "="*55)
    print(f"  Done!")
    print(f"  Rows written : {written}")
    print(f"  Rows skipped : {skipped}")
    print(f"  CSV saved    : {OUTPUT_CSV}")
    print("="*55)

    if written < 40:
        print("\n  [TIP] You need at least 50 images per class.")
        print("  Add more photos and run again.")

if __name__ == "__main__":
    main()