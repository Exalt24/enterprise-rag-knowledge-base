"""Count doors, windows and cabinets on drawing PDFs.

Pages are rendered to images, cut into overlapping tiles and read by a small YOLOX-nano detector exported to ONNX. The same detections can come from a model hosted on
Roboflow instead. The bundled model was trained on drawings made by `synth.py`, so its numbers hold for that generator and not for any real drawing set.
"""

#: Class order is the model's output order. Changing it means retraining.
CLASSES = ("door", "window", "cabinet")

#: The resolution pages are rendered at. The model learned symbol sizes at this value.
DPI = 110
