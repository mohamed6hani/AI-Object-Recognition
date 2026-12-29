"""A web page that finds the objects in your pictures: python app.py, then open http://127.0.0.1:5000"""
import argparse
import base64
import io

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from recognition.detector import LOWEST, Detector, NotAPicture, colour, open_picture


def preview(picture):
    """A small copy the page can show. Browsers cannot open every kind of picture that this program can."""
    picture, file = picture.copy(), io.BytesIO()
    picture.thumbnail((1600, 1600))
    picture.save(file, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()


def create(detector):
    app = Flask(__name__, template_folder="recognition/templates", static_folder="recognition/static")
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

    @app.get("/")
    def page():
        return render_template("index.html", lowest=round(LOWEST * 100))

    @app.post("/objects")
    def objects():
        """The objects in a picture sent as the body. The picture is not saved."""
        picture = open_picture(io.BytesIO(request.get_data()))
        return jsonify(width=picture.width, height=picture.height, preview=preview(picture),
                       objects=[{**thing, "colour": colour(thing["label"])} for thing in detector.find(picture)])

    @app.errorhandler(NotAPicture)
    def not_a_picture(problem):
        return jsonify(error=str(problem)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(problem):
        return jsonify(error="This file is too large. The limit is 20 MB."), 413

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    print("Loading the model...", flush=True)
    create(Detector()).run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
