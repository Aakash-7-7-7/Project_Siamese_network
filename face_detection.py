import cv2
import os
from PIL import Image
import numpy as np


# Load Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def detect_and_crop_all_faces(image_path, save_faces=True):
    """
    Detects ALL faces in an image.
    Returns a list of PIL face images.
    Optionally saves cropped faces to persons/crops/
    """

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        return []

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    face_images = []

    # Create crops directory
    base_dir = os.path.dirname(image_path)
    crops_dir = os.path.join(base_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    image_name = os.path.splitext(os.path.basename(image_path))[0]

    for idx, (x, y, w, h) in enumerate(faces, start=1):

        # -----------------------------
        # Face sanity filters
        # -----------------------------
        aspect_ratio = w / h
        face_area = w * h

        # Filter non-face regions
        if aspect_ratio < 0.75 or aspect_ratio > 1.3:
            continue

        if face_area < 4000:
            continue

        face_bgr = image_bgr[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)

        face_images.append(face_pil)

        if save_faces:
            save_path = os.path.join(
                crops_dir,
                f"{image_name}_face_{idx}.png"
            )
            face_pil.save(save_path)

    return face_images