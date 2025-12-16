# ===============================
# setup.py
# Entry point
# ===============================

import torch
from model import SiameseNetwork
from inference import run_inference
from config import DEVICE


def main():
    print("\n🚀 Starting Siamese Face Recognition System")

    model = SiameseNetwork().to(DEVICE)

    model.load_state_dict(
        torch.load("siamese_embedding101.pth", map_location=DEVICE)
    )

    model.eval()

    run_inference(model)

    print("\n✅ System execution completed")


if __name__ == "__main__":
    main()
