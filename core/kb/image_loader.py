import hashlib

from pathlib import Path
from PIL import Image


class ImageLoader:
    def __init__(self, image_root: str = "data/images"):
        self.image_root = Path(image_root)

    def load(self, image_path: str):
        with Image.open(resolve_image_path(self.image_root, image_path)) as image:
            return image.convert("RGB")


def content_hash(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_image_path(image_root, image_path):
    path = Path(image_path)
    for candidate in (path, image_root / path, image_root / path.name):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Image not found: {image_path}")
