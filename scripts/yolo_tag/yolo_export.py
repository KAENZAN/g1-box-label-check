"""Export the open-vocabulary YOLOE-11s (fixed classes) to a TensorRT FP16 engine."""
from ultralytics import YOLOE
names = ["paper cup", "white paper card", "cardboard box"]
m = YOLOE("yoloe-11s-seg.pt"); m.set_classes(names, m.get_text_pe(names))
print(m.export(format="engine", half=True, imgsz=(736, 1280), device=0, simplify=True, workspace=4))
