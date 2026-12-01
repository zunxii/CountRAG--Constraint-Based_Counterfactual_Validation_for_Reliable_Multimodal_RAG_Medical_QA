"""Deterministic input transformations for the masked retriever."""

from io import BytesIO

from PIL import Image, ImageDraw, ImageFilter


def blur_image(image):
    return image.filter(ImageFilter.GaussianBlur(radius=2))


def compress_image(image):
    with BytesIO() as stream:
        image.save(stream, format="JPEG", quality=25)
        stream.seek(0)
        with Image.open(stream) as compressed:
            return compressed.convert("RGB")


def truncate_text(text):
    words = text.split()
    return " ".join(words[:max(1, (len(words) + 1) // 2)])


IMAGE_PROBES = {"image_blur": blur_image, "image_compression": compress_image}


def occlude_image(image):
    output = image.copy()
    width, height = image.size
    ImageDraw.Draw(output).rectangle((width // 4, height // 4, 3 * width // 4, 3 * height // 4),
                                     fill=(128, 128, 128))
    return output
