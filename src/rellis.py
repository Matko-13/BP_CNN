from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from src.classes import RAW_TO_TRAIN

ROOT = Path("D:/datasets/rellis3d")
IMG_ROOT  = ROOT / "Rellis_3D_pylon_camera_node" / "Rellis-3D"
LBL_ROOT  = ROOT / "Rellis_3D_pylon_camera_node_label_id" / "Rellis-3D"
BIN_ROOT  = ROOT / "Rellis_3D_os1_cloud_node_kitti_bin" / "Rellis-3D"
PLBL_ROOT = ROOT / "Rellis_3D_os1_cloud_node_semantickitti_label_id_20210614" / "Rellis-3D"
INTR_ROOT = ROOT / "Rellis_3D_cam_intrinsic" / "Rellis-3D"
EXTR_ROOT = ROOT / "Rellis_3D_cam2lidar_20210224" / "Rellis_3D"
SPLIT_DIR = ROOT / "Rellis_3D_image_split"

ORIG_W, ORIG_H = 1920, 1200   # over cez img.shape


def read_label_png(path):
    lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    return lab


class RELLISDataset(Dataset):
    def __init__(self, split="train", size=(768, 480)):
        self.size = size
        self.samples = []
        for line in (SPLIT_DIR / f"{split}.lst").read_text().splitlines():
            if not line.strip():
                continue
            img_rel, lbl_rel = line.split()
            seq = img_rel.split("/")[0]
            frame = int(Path(img_rel).name[5:11])      # frame000308-... -> 308
            self.samples.append((seq, frame, IMG_ROOT / img_rel, LBL_ROOT / lbl_rel))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        seq, frame, ip, lp = self.samples[i]
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)      
        lab = read_label_png(lp)
        if self.size:
            w, h = self.size
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
        return {
            "image": img,
            "annotation": RAW_TO_TRAIN[lab],
            "seq": seq,
            "frame": frame,
            "image_path": str(ip),
            "annotation_path": str(lp),
        }

def load_K(seq, scale=1.0):
    fx, fy, cx, cy = np.loadtxt(INTR_ROOT / seq / "camera_info.txt")
    return np.array([[fx * scale, 0, cx * scale],
                     [0, fy * scale, cy * scale],
                     [0, 0, 1]])


@lru_cache(maxsize=None)
def load_T_cam_lidar(seq):
    with open(EXTR_ROOT / seq / "transforms.yaml") as f:
        d = yaml.safe_load(f)["os1_cloud_node-pylon_camera_node"]
    q, t = d["q"], d["t"]
    R = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    T_lidar_cam = np.eye(4)
    T_lidar_cam[:3, :3] = R
    T_lidar_cam[:3, 3] = [t["x"], t["y"], t["z"]]
    return np.linalg.inv(T_lidar_cam)


# ---------------- LiDAR ----------------
def load_scan_points(seq, idx):
    path = BIN_ROOT / seq / "os1_cloud_node_kitti_bin" / f"{idx:06d}.bin"
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]


def load_scan(seq, idx):
    pts = load_scan_points(seq, idx)
    l = PLBL_ROOT / seq / "os1_cloud_node_semantickitti_label_id" / f"{idx:06d}.label"
    raw = np.fromfile(l, dtype=np.uint32) & 0xFFFF
    return pts, RAW_TO_TRAIN[np.minimum(raw, 255)]


def project(points_xyz, T_cam_lidar, K, w, h):
    """Vráti (u, v, hĺbka, indexy pôvodných bodov) pre body v zábere kamery."""
    n = len(points_xyz)
    pts_h = np.hstack([points_xyz, np.ones((n, 1))])
    cam = (T_cam_lidar @ pts_h.T).T[:, :3]
    front = cam[:, 2] > 0.1
    uvw = (K @ cam[front].T).T
    u = uvw[:, 0] / uvw[:, 2]
    v = uvw[:, 1] / uvw[:, 2]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u[ok], v[ok], cam[front][ok, 2], np.flatnonzero(front)[ok]
