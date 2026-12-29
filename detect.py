"""Finds the objects in a picture and saves a copy with labelled boxes: python detect.py photo.jpg"""
import argparse
import sys
from pathlib import Path

from recognition.detector import LOWEST, Detector, NotAPicture, draw, open_picture


def main(arguments=None, detector=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--out", type=Path, help="where to save the copy; by default next to the picture")
    parser.add_argument("--sure", type=float, default=0.6, help="show only objects at least this certain, from 0.3 to 1 (default 0.6)")
    args = parser.parse_args(arguments)
    if not LOWEST <= args.sure <= 1:
        parser.error("--sure must be from 0.3 to 1")
    if not args.picture.is_file():
        sys.exit(f"There is no file called {args.picture}.")
    try:
        picture = open_picture(args.picture)
    except NotAPicture as problem:
        sys.exit(str(problem))
    things = [thing for thing in (detector or Detector()).find(picture) if thing["score"] >= args.sure]
    for thing in things:
        print(f"{thing['score']:4.0%}  {thing['label']}")
    out = args.out or args.picture.with_name(args.picture.stem + "-objects.png")
    try:
        draw(picture, things).save(out)
    except (OSError, ValueError) as problem:
        sys.exit(f"The copy could not be saved: {problem}")
    print(f"{len(things)} found. Saved {out}")


if __name__ == "__main__":
    main()
