# ===============================
# inference.py
# Face matching logic (Siamese)
# ===============================

import os
import torch
import torch.nn.functional as F

from config import TARGET_DIR, PERSONS_DIR
from utils import (
    load_image,                 # grayscale → model input
    load_single_image_from_folder,
    load_image_rgb              # color → debug only
)
from face_detection import detect_and_crop_all_faces


# ===============================
# Tunable parameters (IMPORTANT)
# ===============================

THRESHOLD = 0.035        # absolute match threshold
CONFIDENCE_GAP = 0.01   # separation between best & second-best


# ===============================
# Utility
# ===============================

def euclidean_distance(emb1, emb2):
    """
    Euclidean distance between L2-normalized embeddings
    """
    emb1 = F.normalize(emb1, p=2, dim=1)
    emb2 = F.normalize(emb2, p=2, dim=1)
    return torch.norm(emb1 - emb2, p=2).item()


# ===============================
# Main Inference
# ===============================

def run_inference(model):

    print("\n🔹 Loading target image")

    target_image = load_single_image_from_folder(TARGET_DIR)

    with torch.no_grad():
        target_embedding = model.forward_once(target_image)
        target_embedding = F.normalize(target_embedding, p=2, dim=1)

    print("\n🔹 Comparing with persons folder\n")

    DEBUG_DIR = "debug_faces"
    os.makedirs(DEBUG_DIR, exist_ok=True)

    # ===============================
    # Iterate through persons folder
    # ===============================

    for image_name in os.listdir(PERSONS_DIR):

        image_path = os.path.join(PERSONS_DIR, image_name)

        if not image_name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        faces = detect_and_crop_all_faces(image_path)

        if len(faces) == 0:
            print(f"⚠ {image_name} → No face detected\n")
            continue

        print(f"📸 Image: {image_name}")

        distances = []

        # ===============================
        # Compute embeddings + save COLOR debug faces
        # ===============================

        for idx, face in enumerate(faces, start=1):

            # ---- MODEL INPUT (GRAYSCALE) ----
            face_tensor = load_image(face)

            with torch.no_grad():
                emb = model.forward_once(face_tensor)
                emb = F.normalize(emb, p=2, dim=1)

            dist = euclidean_distance(target_embedding, emb)
            distances.append((idx, dist))

            # ---- DEBUG SAVE (COLOR IMAGE) ----
            face_rgb = load_image_rgb(face)
            save_path = os.path.join(
                DEBUG_DIR,
                f"{os.path.splitext(image_name)[0]}_face_{idx}.png"
            )
            face_rgb.save(save_path)

        # ===============================
        # Sort by distance
        # ===============================

        distances.sort(key=lambda x: x[1])

        best_idx, best_dist = distances[0]
        second_dist = distances[1][1] if len(distances) > 1 else float("inf")

        gap = second_dist - best_dist

        # ===============================
        # Display ranked results
        # ===============================

        d_min = distances[0][1]
        d_max = distances[-1][1]

        for idx, dist in distances:
            similarity = (
                100.0 if d_max == d_min
                else (1 - (dist - d_min) / (d_max - d_min)) * 100
            )

            print(
                f"   {'🟢' if idx == best_idx else '🔴'} "
                f"Face {idx} → "
                f"{'BEST' if idx == best_idx else '     '} | "
                f"Distance = {dist:.4f} | "
                f"Similarity = {similarity:.1f}%"
            )

        # ===============================
        # FINAL DECISION (ROBUST)
        # ===============================

        if best_dist < THRESHOLD and gap > CONFIDENCE_GAP:
            print(
                f"\n✅ MATCH CONFIRMED → Face {best_idx}\n"
                f"🧠 Saved Match → "
                f"{os.path.splitext(image_name)[0]}_face_{best_idx}.png\n"
                f"📏 Distance = {best_dist:.4f} | Gap = {gap:.4f}\n"
            )

        elif best_dist < THRESHOLD:
            print(
                f"\n⚠ AMBIGUOUS MATCH (generic face detected)\n"
                f"📏 Best Distance = {best_dist:.4f} | Gap = {gap:.4f}\n"
            )

        else:
            print(
                f"\n❌ UNKNOWN PERSON\n"
                f"📏 Best Distance = {best_dist:.4f}\n"
            )
