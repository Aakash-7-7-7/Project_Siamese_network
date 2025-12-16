# ===============================
# config.py
# Central configuration file
# ===============================

import torch

# -------------------------------
# Folder paths
# -------------------------------
TARGET_DIR = "images/target"
PERSONS_DIR = "images/persons"

# -------------------------------
# Image & model settings
# MUST MATCH TRAINING
# -------------------------------
IMAGE_SIZE = (64, 64)          # Olivetti resolution
EMBEDDING_SIZE = 128

# -------------------------------
# Matching threshold
# (start conservative)
# -------------------------------
THRESHOLD = 0.04  ## you can choose other value also 
# -------------------------------
# Device configuration
# -------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
