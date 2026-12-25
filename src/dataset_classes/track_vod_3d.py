import os.path
import json
import struct
from datetime import time

import numpy as np
from torch.utils.data import Dataset

from dataset_classes.kitti.kitti_calib import Calibration
from vod.frame.transformations import homogeneous_transformation
from .kitti.kitti_trk_vod import Tracklet_3D
from .kitti.kitti_oxts import load_oxts

from vod.configuration import VodTrackLocations
from vod.frame import FrameDataLoader, FrameTransformMatrix
from models.utils.track4d_utils import filter_moving_boxes, filter_object_points, get_gt_flow_new

# from kitti.kitti_oxts import

import matplotlib
# matplotlib.use('TkAgg', force=True)
import matplotlib.pyplot as plt

# Load: raw + label + ego

class TrackingDataVOD(Dataset):

    def __init__(self, args, data_dir):
        self.eval = args.eval
        self.dataset_path = args.dataset_path
        # set params
        self.dir = data_dir
        self.npoints = args.npoints
        self.num_frames = 1 if self.eval else args.num_frames
        self.aug = args.aug and not self.eval

        test = ['delft_7','delft_8','delft_16','delft_18','delft_20','delft_21','delft_25']
        val = ['delft_1','delft_10','delft_14','delft_22']
        train = ['delft_2','delft_3','delft_4','delft_6','delft_9','delft_11','delft_12','delft_13','delft_19','delft_23','delft_24','delft_26','delft_27']
        self.clips_dir = "./clips"

        if self.eval:
            self.clips = val
        else:
            self.clips = train

        self.pcs = []
        self.features = []
        self.gts = []
        self.frames = []
        self.samples = []
        kitti_locations = VodTrackLocations(root_dir=self.dataset_path,
                                            output_dir=self.dataset_path,
                                            frame_set_path="",
                                            pred_dir="",
                                            )
        for clip_idx, clip in enumerate(self.clips):
            txt_path = os.path.join(self.clips_dir, clip + '.txt')
            with open(txt_path) as f:
                frames = f.read().splitlines()

            lbls = []
            transforms = []
            odom_radar = []
            for frame in frames:
                frame_data = FrameDataLoader(kitti_locations=kitti_locations, frame_number=frame)
                transforms.append(FrameTransformMatrix(frame_data))
                lbls.append(load_labels(frame_data.raw_tracking_labels, int(frame)).data.get(int(frame), dict()))
                try:
                    with open(os.path.join(kitti_locations.pose_dir, frame + '.json')) as f:
                        odom_cam = np.array(json.loads(f.readline())["odomToCamera"]).reshape(4, 4)
                    cam_radar = transforms[-1].t_camera_radar
                    odom_radar.append(np.dot(odom_cam, cam_radar))
                except:
                    odom_radar.append(None)
                self.pcs.append(frame_data.radar_data[:, :3])
                self.features.append(frame_data.radar_data[:, 3:6])
                self.frames.append(int(frame))

            for i in range(len(frames)):
                if odom_radar[i] is None and i + 2 < len(frames):
                    odom_radar[i] = odom_radar[i + 1] @ np.linalg.inv(odom_radar[i + 2]) @ odom_radar[i + 1]
                elif odom_radar[i] is None:
                    odom_radar[i] = odom_radar[i - 1] @ np.linalg.inv(odom_radar[i - 2]) @ odom_radar[i - 1]

            first = len(self.gts)
            states, vels = filter_moving_boxes(lbls, transforms, odom_radar)
            for i in range(len(frames)):
                pc = self.pcs[first + i].astype(np.float64)
                feature = self.features[first + i]
                cls, cls_obj_id, objs_vel, objs_centre, objs_size = filter_object_points(lbls[i], states[i], vels[i], pc,
                                                                                         feature[:, 2], transforms[i])
                gt_flow = get_gt_flow_new(pc, feature, objs_vel, odom_radar, i)
                self.gts.append(np.hstack((cls[:, None], cls_obj_id[:, None], gt_flow, objs_centre, objs_size[:, None])))

            last = len(self.gts) - 1
            for i in range(first, last - self.num_frames + 2, self.num_frames):
                self.samples.append((i, first, last, clip_idx))

    def __getitem__(self, index):

        idx, first, last, clip_idx = self.samples[index]
        if not self.eval:
            idx = min(idx + np.random.randint(self.num_frames), last - self.num_frames + 1)

        raw_pc = np.zeros((self.num_frames + 1, self.npoints, 3), dtype=np.float32)
        features = np.zeros((self.num_frames + 1, self.npoints, 3), dtype=np.float32)
        mask = np.zeros((self.num_frames + 1, self.npoints), dtype=bool)
        gt = np.zeros((self.num_frames + 1, self.npoints, 9), dtype=np.float32)
        gt[:, :, 0] = -1
        for i in range(self.num_frames + 1):
            if idx + i - 1 < first:
                continue
            n = self.pcs[idx + i - 1].shape[0]
            raw_pc[i, :n] = self.pcs[idx + i - 1]
            features[i, :n] = self.features[idx + i - 1]
            gt[i, :n] = self.gts[idx + i - 1]
            mask[i, :n] = True
        mask_prev = mask[:-1].copy()

        if self.aug:
            angle = np.radians(np.random.uniform(-20, 20))
            flip = np.random.choice([-1.0, 1.0])
            rot = np.array([[np.cos(angle), -np.sin(angle) * flip], [np.sin(angle), np.cos(angle) * flip]], dtype=np.float32)
            raw_pc[:, :, :2] = raw_pc[:, :, :2] @ rot.T
            gt[:, :, 2:4] = gt[:, :, 2:4] @ rot.T
            gt[:, :, 5:7] = gt[:, :, 5:7] @ rot.T
            raw_pc[:, :, :2] += np.random.normal(0, 0.03, raw_pc[:, :, :2].shape) * mask[:, :, None]
            features[:, :, 0] += np.random.normal(0, 1.0, mask.shape) * mask
            mask_prev &= np.random.rand(*mask_prev.shape) >= 0.1
            mask_prev &= np.random.rand(self.num_frames, 1) >= 0.1

        raw_pc0 = raw_pc[1:]
        raw_pc1 = raw_pc[:-1]
        features0 = features[1:]
        features1 = features[:-1]
        curr_idx = np.array(self.frames[idx:idx + self.num_frames])
        new_seq = idx == first
        return raw_pc0, raw_pc1, features0, features1, mask[1:], mask_prev, gt[1:], curr_idx, self.clips[clip_idx], new_seq

    def __len__(self):
        return len(self.samples)


def load_poses(oxts_path, seq):
    file_path = os.path.join(oxts_path, str(seq).zfill(4) + '.txt')
    oxts = load_oxts(file_path)
    return oxts


def load_labels(labels, frame):
    labels_trk = Tracklet_3D(labels, frame)
    return labels_trk


def load_calib(calib_path, seq):
    file_path = os.path.join(calib_path, str(seq).zfill(4) + '.txt')
    calib = Calibration(file_path)
    return calib


def load_raw_pc(velodyne_path, seq):
    seq_path = os.path.join(velodyne_path, str(seq).zfill(4))
    _, _, files = next(os.walk(seq_path))
    file_count = len(files)
    raw_pc = []

    for i in range(file_count):
        file_path = os.path.join(seq_path, str(i).zfill(6) + '.bin')

        point_cloud_data = np.fromfile(file_path, '<f4')  # little-endian float32
        point_cloud_data = np.reshape(point_cloud_data, (-1, 4))  # x, y, z, r

        raw_pc.append(point_cloud_data)

    return raw_pc


def load_raw_pc_frame(velodyne_path, frame):
    # seq_path = os.path.join(velodyne_path, str(seq).zfill(4))
    file_path = os.path.join(velodyne_path, str(frame).zfill(5) + '.bin')

    raw_pc = np.fromfile(file_path, '<f4')  # little-endian float32
    raw_pc = np.reshape(raw_pc, (-1, 4))  # x, y, z, r

    return raw_pc