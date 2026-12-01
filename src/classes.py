import numpy as np

# (raw_id, názov, (R, G, B))
RELLIS_CLASSES = [
    (0,  "void",     (0, 0, 0)),
    (1,  "dirt",     (108, 64, 20)),
    (3,  "grass",    (0, 102, 0)),
    (4,  "tree",     (0, 255, 0)),
    (5,  "pole",     (0, 153, 153)),
    (6,  "water",    (0, 128, 255)),
    (7,  "sky",      (0, 0, 255)),
    (8,  "vehicle",  (255, 255, 0)),
    (9,  "object",   (255, 0, 127)),
    (10, "asphalt",  (64, 64, 64)),
    (12, "building", (255, 0, 0)),
    (15, "log",      (102, 0, 0)),
    (17, "person",   (204, 153, 255)),
    (18, "fence",    (102, 0, 204)),
    (19, "bush",     (255, 153, 204)),
    (23, "concrete", (170, 170, 170)),
    (27, "barrier",  (41, 121, 255)),
    (31, "puddle",   (134, 255, 239)),
    (33, "mud",      (99, 66, 34)),
    (34, "rubble",   (110, 22, 138)),
]

NUM_CLASSES = len(RELLIS_CLASSES)                     
CLASS_NAMES = [name for _, name, _ in RELLIS_CLASSES]

CLASS_TO_COLOR = np.array([c for _, _, c in RELLIS_CLASSES], dtype=np.uint8)

RAW_TO_TRAIN = np.zeros(256, dtype=np.uint8)
for train_id, (raw_id, _, _) in enumerate(RELLIS_CLASSES):
    RAW_TO_TRAIN[raw_id] = train_id

TRAIN_TO_RAW = np.array([raw for raw, _, _ in RELLIS_CLASSES], dtype=np.uint8)