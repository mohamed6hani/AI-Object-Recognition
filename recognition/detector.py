"""Finds objects with Faster R-CNN, a network trained by the PyTorch team on the COCO pictures."""
import threading

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.models import detection
from torchvision.transforms.functional import pil_to_tensor

LOWEST = 0.3  # less certain finds are mostly wrong and are never shown
MOST_PIXELS = 40_000_000


class NotAPicture(ValueError):
    pass


def open_picture(file):
    """Any common picture, the right way up and in plain colours."""
    try:
        picture = Image.open(file)
        if picture.width * picture.height > MOST_PIXELS:
            raise NotAPicture("This picture is too large. Use one below 40 megapixels.")
        picture = ImageOps.exif_transpose(picture)  # phones save the picture sideways, with a note to turn it
        if picture.has_transparency_data:
            clear = picture.convert("RGBA")
            picture = Image.new("RGBA", clear.size, "white")
            picture.alpha_composite(clear)
        picture = picture.convert("RGB")
    except NotAPicture:
        raise
    except Exception as problem:  # Pillow raises many kinds of errors for damaged files
        raise NotAPicture("This file could not be read as a picture.") from problem
    if min(picture.size) < 16:
        raise NotAPicture("This picture is too small.")
    if max(picture.size) > 100 * min(picture.size):  # shrunk for the network, nothing would be left of the short side
        raise NotAPicture("This picture is too long and narrow.")
    return picture


class Detector:
    def __init__(self, model=None, labels=None, device=None):
        """Loads the trained network. The first time, torchvision downloads it (175 MB) and keeps it."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            model, labels = detection.fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=LOWEST), weights.meta["categories"]
        self.model, self.labels = model.eval().to(self.device), labels
        self.lock = threading.Lock()  # one picture at a time, so that memory does not run out

    def find(self, picture):
        """[{"label", "score", "box": [left, top, right, bottom]}], the most certain first."""
        with self.lock, torch.inference_mode():
            found = self.model([pil_to_tensor(picture).to(self.device).float() / 255])[0]
        things = [{"label": self.labels[label], "score": round(score, 3), "box": [round(side, 1) for side in box]}
                  for label, score, box in zip(found["labels"].tolist(), found["scores"].tolist(), found["boxes"].tolist()) if score >= LOWEST]
        return sorted(things, key=lambda thing: -thing["score"])


def colour(label):
    """The same colour for the same kind of object, every time."""
    number = 0
    for letter in label:
        number = (number * 31 + ord(letter)) % 360
    return f"hsl({number}, 75%, 32%)"  # dark enough for white text


def draw(picture, things):
    """A copy of the picture with a labelled box around each object."""
    picture = picture.copy()
    pen, size = ImageDraw.Draw(picture), max(12, min(picture.size) // 28)
    font = ImageFont.load_default(size)
    for thing in reversed(things):  # the most certain on top
        left, top, right, bottom = thing["box"]
        text = f"{thing['label']} {thing['score']:.0%}"
        pen.rectangle((left, top, right, bottom), outline=colour(thing["label"]), width=max(2, size // 6))
        x0, y0, x1, y1 = pen.textbbox((0, 0), text, font=font)
        width, height = x1 - x0 + size // 2, y1 - y0 + size // 2
        x = max(0, min(left, picture.width - width))
        y = top - height if top >= height else top
        pen.rectangle((x, y, x + width, y + height), fill=colour(thing["label"]))
        pen.text((x + size // 4 - x0, y + size // 4 - y0), text, fill="white", font=font)
    return picture
