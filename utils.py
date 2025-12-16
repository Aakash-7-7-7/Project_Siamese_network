import os
from PIL import Image
import torchvision.transforms as transforms
from config import IMAGE_SIZE, DEVICE

# -------------------------------
# MODEL TRANSFORM (GRAYSCALE)
# -------------------------------
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

def load_image(image_input):
    """
    For MODEL (grayscale)
    Returns: (1, 1, H, W)
    """
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        raise TypeError("load_image expects a file path or PIL Image")

    image = transform(image)
    return image.unsqueeze(0).to(DEVICE)


# -------------------------------
# DEBUG LOADER (COLORFUL)
# -------------------------------
def load_image_rgb(image_input):
    """
    For DEBUG only (color image)
    Returns: PIL RGB image
    """
    if isinstance(image_input, str):
        return Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    else:
        raise TypeError("load_image_rgb expects a file path or PIL Image")


def load_single_image_from_folder(folder_path):
    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if len(files) == 0:
        raise RuntimeError("Target folder is empty")

    return load_image(os.path.join(folder_path, files[0]))
