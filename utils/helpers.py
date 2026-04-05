# utils/helpers.py
import time, cv2

# Full COCO 80-class map grouped into display categories
HUMAN_CLASSES   = {0: "person"}
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle",
                   5: "bus", 7: "truck"}
ANIMAL_CLASSES  = {15: "cat", 16: "dog", 17: "horse", 18: "sheep",
                   19: "cow", 20: "elephant", 21: "bear",
                   22: "zebra", 23: "giraffe"}
BIRD_CLASSES    = {14: "bird"}

# Everything else = "object"
COCO_NAMES = {
    0:"person",1:"bicycle",2:"car",3:"motorcycle",4:"airplane",
    5:"bus",6:"train",7:"truck",8:"boat",9:"traffic light",
    10:"fire hydrant",11:"stop sign",12:"parking meter",13:"bench",
    14:"bird",15:"cat",16:"dog",17:"horse",18:"sheep",19:"cow",
    20:"elephant",21:"bear",22:"zebra",23:"giraffe",24:"backpack",
    25:"umbrella",26:"handbag",27:"tie",28:"suitcase",29:"frisbee",
    30:"skis",31:"snowboard",32:"sports ball",33:"kite",34:"baseball bat",
    35:"baseball glove",36:"skateboard",37:"surfboard",38:"tennis racket",
    39:"bottle",40:"wine glass",41:"cup",42:"fork",43:"knife",44:"spoon",
    45:"bowl",46:"banana",47:"apple",48:"sandwich",49:"orange",
    50:"broccoli",51:"carrot",52:"hot dog",53:"pizza",54:"donut",
    55:"cake",56:"chair",57:"couch",58:"potted plant",59:"bed",
    60:"dining table",61:"toilet",62:"tv",63:"laptop",64:"mouse",
    65:"remote",66:"keyboard",67:"cell phone",68:"microwave",
    69:"oven",70:"toaster",71:"sink",72:"refrigerator",73:"book",
    74:"clock",75:"vase",76:"scissors",77:"teddy bear",78:"hair drier",
    79:"toothbrush",
}


def get_class_name(cid: int) -> str:
    return COCO_NAMES.get(cid, "unknown")


def get_category(cid: int) -> str:
    if cid in HUMAN_CLASSES:   return "human"
    if cid in VEHICLE_CLASSES: return "vehicle"
    if cid in ANIMAL_CLASSES:  return "animal"
    if cid in BIRD_CLASSES:    return "bird"
    return "object"            # bottles, phones, bags, etc.


class FPSCounter:
    def __init__(self, window: float = 2.0):
        self.window = window
        self._ts: list[float] = []

    def tick(self) -> float:
        now = time.time()
        self._ts.append(now)
        self._ts = [t for t in self._ts if t >= now - self.window]
        return len(self._ts) / self.window


def current_timestamp() -> str:
    return time.strftime("%H:%M:%S")


def resize_frame(frame, max_width: int = 1280):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))