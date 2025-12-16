from PIL import Image, ImageDraw, ImageFont
import os

def save_comparison_image(
    target_face,
    candidate_face,
    image_name,
    face_idx,
    distance,
    similarity,
    is_best
):
    """
    Saves side-by-side comparison image
    """

    # Resize both faces to same size
    size = (224, 224)
    target_face = target_face.resize(size)
    candidate_face = candidate_face.resize(size)

    # Create canvas
    canvas = Image.new("RGB", (size[0] * 2, size[1]), (255, 255, 255))
    canvas.paste(target_face, (0, 0))
    canvas.paste(candidate_face, (size[0], 0))

    draw = ImageDraw.Draw(canvas)

    # Text
    status = "BEST MATCH" if is_best else "NOT BEST"
    text = (
        f"{status}\n"
        f"Distance: {distance:.4f}\n"
        f"Similarity: {similarity:.1f}%"
    )

    draw.text((10, 10), "TARGET", fill=(0, 255, 0))
    draw.text((size[0] + 10, 10), f"FACE {face_idx}", fill=(255, 0, 0))
    draw.text((10, size[1] - 60), text, fill=(255, 255, 0))

    # Save
    os.makedirs("results", exist_ok=True)
    save_path = os.path.join(
        "results",
        f"{os.path.splitext(image_name)[0]}_face_{face_idx}.png"
    )

    canvas.save(save_path)
