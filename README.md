# AI Object Recognition

Finds everyday objects in a picture and draws a labelled box around each one. Use it as a web page or from the command line.

![The web page showing a cup, a spoon and a table with labelled boxes](images/page.png)

*The spoon is counted twice, which is a mistake. Moving the slider to 90% removes the second one.*

It uses Faster R-CNN, a network already trained by the PyTorch team on [COCO](https://cocodataset.org), a set of everyday photos with 80 kinds of objects, such as people, cars, cats, cups and chairs. This project does not train anything itself.

**Tools:** Python, PyTorch, torchvision, Flask

## Run it

Tested with Python 3.10 on Windows.

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and choose a picture, or drop one on the page. The slider hides the objects it is less sure about.

Or without the page:

```
python detect.py photo.jpg
```

This saves `photo-objects.png` next to the picture. Add `--sure 0.8` to keep only the objects it is at least 80% sure about.

The first start downloads the trained network (175 MB) from PyTorch.

## Results

This is what it found in some photos it was tried on, with the slider at 60%:

| Photo | Found |
|---|---|
| A cat | the cat |
| A cup of coffee | cup, spoon and table, with the spoon counted twice |
| Two kittens in a basket | both kittens, and a third one (70%) that is not there |
| Four kittens in a basket | three cats, because two sitting close together became one |
| A park with people far away | 20 people |
| A living room | couch, chair, plant, vases, table and bowls, but also a wooden stool as a "vase" (96%) |

These few photos show how it behaves. They are not a measurement. PyTorch reports a score of 46.7 (box mAP) for this network on the COCO validation pictures.

One picture takes about 3 seconds on a laptop processor (Intel i7-9850H) and under a second on its graphics card (Nvidia Quadro P620).

## How it works

| File | What it does |
|---|---|
| `recognition/detector.py` | Opens the picture, runs the network and draws the boxes |
| `app.py` | The web page's server |
| `detect.py` | The command |
| `test_recognition.py` | The tests |

It began as two small web drafts in January 2025: one listed the names of the objects, and the other drew boxes with a different library. In December 2026 they became this one app, with the slider, the command and the tests. It now also reads transparent, black-and-white and sideways phone pictures.

## Good to know

- It only knows [its 80 kinds of objects](https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection). Anything else is missed or given the nearest name it knows.
- A percentage is how sure the network is, not how often it is right. The stool above shows the difference.
- The web page runs on your own computer only. Pictures are not saved or sent anywhere.

## Tests

```
python -m unittest
```

They use a stand-in for the network, so they need no download.

## Credits

- The network and its training: [PyTorch torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html).
- The coffee photo is by Rachel Michetti, courtesy of Pikolo Espresso Bar, and free of copyright (CC0).
