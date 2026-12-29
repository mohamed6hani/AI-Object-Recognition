"""Run with: python -m unittest. A stand-in takes the place of the trained network, so nothing is downloaded."""
import base64
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

import detect
from app import create
from recognition.detector import Detector, NotAPicture, colour, draw, open_picture

LABELS = ["nothing", "cat", "cup"]


class StandIn(torch.nn.Module):
    """Answers like torchvision's detectors: boxes, labels and scores for every picture."""

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, pictures):
        self.seen = pictures[0]
        return [{"boxes": torch.tensor([[1.04, 2, 30, 40], [50, 0, 90, 20], [0, 0, 5, 5]]), "labels": torch.tensor([2, 1, 1]),
                 "scores": torch.tensor([0.5, 0.91234, 0.1])}]


def saved(picture, kind="PNG", **details):
    file = io.BytesIO()
    picture.save(file, kind, **details)
    file.seek(0)
    return file


class Opening(unittest.TestCase):
    def test_every_kind_of_picture_becomes_plain_colours(self):
        for mode in ("RGB", "RGBA", "L", "LA", "P", "1", "I;16"):
            picture = open_picture(saved(Image.new(mode, (40, 30))))
            self.assertEqual((picture.mode, picture.size), ("RGB", (40, 30)), mode)
        self.assertEqual(open_picture(saved(Image.new("CMYK", (40, 30)), "JPEG")).mode, "RGB")

    def test_see_through_parts_become_white(self):
        self.assertEqual(open_picture(saved(Image.new("RGBA", (40, 30), (0, 0, 0, 0)))).getpixel((5, 5)), (255, 255, 255))

    def test_sideways_phone_pictures_are_turned(self):
        note = Image.Exif()
        note[0x0112] = 6
        self.assertEqual(open_picture(saved(Image.new("RGB", (40, 30)), "JPEG", exif=note)).size, (30, 40))

    def test_unusable_files(self):
        whole = saved(Image.effect_noise((200, 200), 50)).getvalue()
        for bad in (b"", b"hello", whole[:len(whole) // 2], saved(Image.new("RGB", (5, 5))).getvalue(), saved(Image.new("1", (8000, 6000))).getvalue(),
                    saved(Image.new("RGB", (4000, 20))).getvalue()):
            with self.assertRaises(NotAPicture):
                open_picture(io.BytesIO(bad))


class Finding(unittest.TestCase):
    def setUp(self):
        self.model = StandIn()
        self.detector = Detector(self.model, LABELS, "cpu")

    def test_names_order_and_doubtful_ones_left_out(self):
        self.assertEqual(self.detector.find(Image.new("RGB", (100, 60))), [
            {"label": "cat", "score": 0.912, "box": [50, 0, 90, 20]}, {"label": "cup", "score": 0.5, "box": [1, 2, 30, 40]}])

    def test_the_network_gets_colours_from_0_to_1(self):
        self.detector.find(Image.new("RGB", (100, 60), (255, 0, 51)))
        self.assertEqual(self.model.seen.shape, (3, 60, 100))
        self.assertTrue(torch.allclose(self.model.seen[:, 0, 0], torch.tensor([1, 0, 0.2])))

    def test_drawing_leaves_the_original_alone(self):
        picture = Image.new("RGB", (100, 60), "white")
        drawn = draw(picture, self.detector.find(picture))
        self.assertEqual(picture.getcolors(), [(6000, (255, 255, 255))])
        self.assertNotEqual(drawn.getpixel((1, 30)), (255, 255, 255))
        self.assertEqual(drawn.size, picture.size)
        self.assertEqual(colour("cat"), colour("cat"))
        self.assertNotEqual(colour("cat"), colour("dog"))


class Using(unittest.TestCase):
    def setUp(self):
        self.detector = Detector(StandIn(), LABELS, "cpu")
        self.web = create(self.detector).test_client()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_command(self, *arguments):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            detect.main([str(a) for a in arguments], self.detector)
        return said.getvalue()

    def test_command(self):
        Image.new("RGB", (100, 60)).save(self.folder / "a.jpg")
        self.assertIn("91%  cat\n1 found", self.run_command(self.folder / "a.jpg"))
        with Image.open(self.folder / "a-objects.png") as copy:
            self.assertEqual(copy.size, (100, 60))
        self.assertIn("2 found", self.run_command(self.folder / "a.jpg", "--sure", "0.4", "--out", self.folder / "b.jpg"))

    def test_command_problems(self):
        (self.folder / "text.jpg").write_text("hello")
        Image.new("RGB", (100, 60)).save(self.folder / "a.jpg")
        for arguments, words in (((self.folder / "none.jpg",), "no file called"), ((self.folder / "text.jpg",), "could not be read"),
                                 ((self.folder / "a.jpg", "--out", self.folder / "a.nonsense"), "could not be saved")):
            with self.assertRaisesRegex(SystemExit, words):
                self.run_command(*arguments)
        for sure in ("0.1", "2", "nan"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as said:
                self.run_command(self.folder / "a.jpg", "--sure", sure)
            self.assertIn("from 0.3 to 1", said.getvalue())

    def test_page(self):
        self.assertIn(b"Object Recognition", self.web.get("/").data)
        got = self.web.post("/objects", data=saved(Image.new("RGB", (100, 60)))).json
        self.assertEqual((got["width"], got["height"], [thing["label"] for thing in got["objects"]]), (100, 60, ["cat", "cup"]))

    def test_page_gets_a_copy_that_browsers_can_show(self):
        got = self.web.post("/objects", data=saved(Image.new("RGB", (3200, 800), "red"), "TIFF")).json
        self.assertTrue(got["preview"].startswith("data:image/jpeg;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(got["preview"].split(",")[1]))) as copy:
            self.assertEqual((copy.format, copy.size, got["width"]), ("JPEG", (1600, 400), 3200))

    def test_page_problems(self):
        for data, status in ((b"", 400), (b"hello", 400), (b"0" * (20 * 1024 * 1024 + 1), 413)):
            got = self.web.post("/objects", data=data)
            self.assertEqual(got.status_code, status)
            self.assertTrue(got.json["error"])


if __name__ == "__main__":
    unittest.main()
