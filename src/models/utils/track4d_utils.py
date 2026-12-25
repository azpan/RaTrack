import math
import os
import random
from dataset_classes.track_kitti_3d import load_detection

import torch
import torch.nn.functional as F
import numpy as np
from scipy import interpolate
from matplotlib import pyplot as plt

from dataset_classes.kitti.box import Box3D
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from vod.frame.transformations import homogeneous_transformation


def obj_centre(obj):
    """
    3 N
    """
    return torch.mean(obj, dim=2)


def euc_distance(p1, p2):
    return (torch.tensor(p1).cuda() - torch.tensor(p2).cuda()).pow(2).sum(dim=1).sqrt()


def find_nearest_obj_coord(obj_coord, obj_centres):
    if len(obj_centres) == 0:
        return None
    objs_coords = obj_centres
    dist = euc_distance(obj_coord, objs_coords)
    nearest_id = torch.argmin(dist, dim=1)
    return nearest_id


def find_nearest_obj(obj, objects):
    obj_coord = obj_centre(obj)
    nearest_id = 0
    nearest_dist = float('inf')
    for obj_id, obj_prev in objects.items():
        # TODO: use sum of point distances instead of object centre
        obj_prev_coord = obj_centre(obj_prev)
        dist = euc_distance(obj_coord, obj_prev_coord)
        if dist < nearest_dist:
            nearest_id = obj_id
            nearest_dist = dist
    return nearest_id


def iou_points(obj_a, obj_b):
    obj_a = np.array(obj_a[:, 3:6])
    obj_b = np.array(obj_b)
    
    total_p = obj_a.shape[0] + obj_b.shape[0]
    common_p = 0

    for i in range(obj_a.shape[0]):
        p1 = obj_a[i]
        for j in range(obj_b.shape[0]):
            p2 = obj_b[j]
            dist = np.linalg.norm(p1 - p2)
            if dist < 0.00001:
                common_p += 1
                continue
    
    if total_p - common_p == 0:
        return 0

    return common_p / (total_p - common_p)


def map_gt_objects(gt_obj_centres, gt_objs1, objects):
    # label_id: id
    mapping = dict()
    mapping_inv = dict()

    gt_centres = [c.unsqueeze(2) for _, c in gt_obj_centres.items()]
    if len(gt_centres) == 0:
        return dict(), dict()
    # Use IoU instead of distance in the future
    gt_used = []
    for key, obj in objects.items():

        best_iou = 0
        best_gt = -1
        for gt_key, gt in gt_objs1.items():
            iou = iou_points(obj[0].detach().cpu().numpy().T, gt[0].detach().cpu().numpy().T)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_key
        if best_gt == -1 or best_gt in gt_used:
            mapping[-random.randint(99999, 9999999999999999)] = key
            mapping_inv[key] = -random.randint(99999, 9999999999999999)
            continue

        mapping[best_gt] = key
        mapping_inv[key] = gt_key
        gt_used.append(best_gt)
    return mapping, mapping_inv


def points_in_boxes(pc, centres, rots, extents, margin=0.0):
    local = np.abs(np.einsum('mnk,mkj->mnj', pc[None, :, :] - centres[:, None, :], rots))
    in_box = np.all(local <= extents[:, None, :] / 2 + margin, axis=-1)
    dist = np.linalg.norm(np.maximum(local - extents[:, None, :] / 2, 0)[..., :2], axis=-1)
    return in_box, dist


def filter_object_points(labels, states, vels, pc, vr, transforms):
    num_pts = pc.shape[0]
    cls = np.zeros(num_pts, dtype=int)
    cls_obj_id = np.full(num_pts, -1)
    objs_vel = np.zeros((num_pts, 2))
    objs_centre = np.zeros((num_pts, 3))
    objs_size = np.zeros(num_pts)

    pc_hom = np.hstack((pc, np.ones((num_pts, 1))))
    pc_cam = homogeneous_transformation(pc_hom, transforms.t_camera_radar)
    pc_lidar = homogeneous_transformation(pc_hom, transforms.t_lidar_radar)
    proj = transforms.camera_projection_matrix
    u = proj[0, 0] * pc_cam[:, 0] / np.maximum(pc_cam[:, 2], 1e-6) + proj[0, 2]
    region = (pc_cam[:, 2] > 0.1) & (u >= 0) & (u < 1936) & (np.linalg.norm(pc_lidar[:, :2], axis=1) <= 50)

    if len(labels) == 0 or num_pts == 0:
        cls[~region] = -1
        return cls, cls_obj_id, objs_vel, objs_centre, objs_size

    ids = np.array(list(labels.keys()))
    types = np.array([label.type for label in labels.values()])
    boxes = [get_bbx_param([label.h, label.w, label.l, label.x, label.y, label.z, label.ry], transforms, 'radar')
             for label in labels.values()]
    centres = np.array([box[0] for box in boxes])
    rots = np.array([box[1] for box in boxes])
    extents = np.array([box[2] for box in boxes])
    states = np.array([states[key] for key in ids])
    vels = np.array([vels[key] for key in ids])

    # Combine riders and their bicycles
    host = np.arange(len(ids))
    is_host = np.isin(types, ['Cyclist', 'bicycle', 'moped_scooter', 'motor', 'ride_other', 'ride_uncertain'])
    for i in np.where(types == 'rider')[0]:
        if not is_host.any():
            continue
        dist = np.linalg.norm(centres[is_host, :2] - centres[i, :2], axis=1)
        if dist.min() > 1.0:
            continue
        nearest_id = np.where(is_host)[0][dist.argmin()]
        host[i] = nearest_id
        if states[i] == 1 or states[nearest_id] == 1:
            states[nearest_id] = 1
        elif states[i] == 0 and states[nearest_id] == 2:
            states[nearest_id] = 0
        if np.isnan(vels[nearest_id]).any():
            vels[nearest_id] = vels[i]
    vels = np.nan_to_num(vels)

    in_box, _ = points_in_boxes(pc, centres, rots, extents)
    vol = np.where(in_box, np.prod(extents, axis=1)[:, None], np.inf)
    obj = np.where(np.isfinite(vol.min(0)), host[vol.argmin(0)], -1)
    in_obj = obj >= 0
    pts_state = np.where(in_obj, states[obj], 0)
    num = np.bincount(obj[in_obj], minlength=len(ids))
    centroids = np.stack([np.bincount(obj[in_obj], weights=pc[in_obj, d], minlength=len(ids)) for d in range(3)], 1)
    centroids = np.where(num[:, None] > 0, centroids / np.maximum(num, 1)[:, None], centres)
    sizes = np.linalg.norm(extents[:, :2] / 2, axis=1)

    objs_vel[pts_state == 1] = vels[obj[pts_state == 1]]
    objs_centre[in_obj] = centroids[obj[in_obj]] - pc[in_obj]
    objs_size[in_obj] = sizes[obj[in_obj]]
    mov_obj_id = np.where(pts_state == 1, ids[obj], -1)
    cls_obj_id = mov_obj_id.copy()

    margin = np.array([0.4, 0.4, 2.0])
    sel = np.where(states[host] == 1)[0]
    if len(sel) > 0:
        in_box, dist = points_in_boxes(pc, centres[sel], rots[sel], extents[sel], margin)
        dist = np.where(in_box, dist, np.inf)
        nearest_id = host[sel[dist.argmin(0)]]
        los = pc[:, :2] / np.maximum(np.linalg.norm(pc[:, :2], axis=1, keepdims=True), 1e-6)
        vr_obj = (los * vels[nearest_id]).sum(1)
        thres = np.clip(0.5 * np.abs(vr_obj), 0.3, 1.0)
        agree = np.isfinite(dist.min(0)) & ~in_obj & (np.abs(vr - vr_obj) <= thres) & (np.abs(vr_obj) >= 0.5)
        mov_obj_id[agree] = ids[nearest_id[agree]]
        objs_vel[agree] = vels[nearest_id[agree]]
        objs_centre[agree] = centroids[nearest_id[agree]] - pc[agree]
        objs_size[agree] = sizes[nearest_id[agree]]

    near = np.zeros(num_pts, dtype=bool)
    movers = states != 0
    if movers.any():
        near = points_in_boxes(pc, centres[movers], rots[movers], extents[movers], margin)[0].any(0) & (pts_state != 1)

    cls = (mov_obj_id >= 0).astype(int)
    cls[~region | (pts_state == 2) | (near & (mov_obj_id < 0))] = -1
    objs_size[~region] = 0

    return cls, cls_obj_id, objs_vel, objs_centre, objs_size


def filter_object_points_box(labels, pc, det_boxes):
    pc = pc.permute(0, 2, 1).detach().cpu().numpy()
    gt_boxes = dict()
    gt_boxes_centre = dict()
    for key, label in labels.items():
        box = Box3D(x=label.x,
                    y=label.y,
                    z=label.z,
                    h=label.h,
                    w=label.w,
                    l=label.l,
                    ry=label.ry)
        gt_boxes[label.id] = box
        rot = o3d.geometry.get_rotation_matrix_from_axis_angle([0, label.ry, 0])
        gt_boxes[label.id] = o3d.geometry.OrientedBoundingBox(np.array(Box3D.box2corners3d_camcoord(box).mean(axis=0)),
                                                           rot,
                                                           np.array([label.l, label.h, label.w]))
        gt_boxes_centre[label.id] = Box3D.box2corners3d_camcoord(box).mean(axis=0)
    boxes = dict()
    for det_box in det_boxes:
        box = Box3D(x=det_box.x,
                    y=det_box.y,
                    z=det_box.z,
                    h=det_box.h,
                    w=det_box.w,
                    l=det_box.l,
                    ry=det_box.ry)
        rot = o3d.geometry.get_rotation_matrix_from_axis_angle([0, box.ry, 0])
        box_centre = Box3D.box2corners3d_camcoord(box).mean(axis=0)
        gt_idx = find_nearest_obj_coord(box_centre, torch.tensor(list(gt_boxes_centre.values())).unsqueeze(0))
        gt_id = list(gt_boxes_centre.keys())[gt_idx]
        boxes[gt_id] = o3d.geometry.OrientedBoundingBox(np.array(Box3D.box2corners3d_camcoord(box).mean(axis=0)),
                                                        rot,
                                                        np.array([box.l, box.h, box.w]))
    cls = torch.full((pc.shape[2],), False).cuda()
    pc_fil = []
    objs = dict()
    objs_idx = dict()
    objs_centre = dict()
    cls_obj_id = torch.full((pc.shape[2],), -1).cuda()
    for obj_id, box in boxes.items():
        pc_ = o3d.utility.Vector3dVector(pc[0].T)
        in_box_idx = box.get_point_indices_within_bounding_box(pc_)
        if len(in_box_idx) == 0:
            continue
        cls[in_box_idx] = True
        cls_obj_id[in_box_idx] = obj_id
        objs[obj_id] = torch.tensor(pc[:, :, in_box_idx]).cuda()
        objs_centre[obj_id] = obj_centre(objs[obj_id])
        objs_idx[obj_id] = torch.tensor(in_box_idx).cuda()
        if len(pc_fil) == 0:
            pc_fil = torch.tensor(pc[:, :, in_box_idx]).cuda()
        else:
            pc_fil = torch.cat((pc_fil,  torch.tensor(pc[:, :, in_box_idx]).cuda()), dim=2)

    if len(pc_fil) == 0:
        pc_fil = None

    return pc_fil, torch.tensor(cls), objs, objs_idx, objs_centre, cls_obj_id


def filter_object_points2(labels, pc):
    pc = pc.permute(0, 2, 1)
    boxes = dict()
    bbb = dict()
    for key, label in labels.items():
        box = Box3D(x=label.x,
                    y=label.y,
                    z=label.z,
                    h=label.h,
                    w=label.w,
                    l=label.l,
                    ry=label.ry)
        boxes[label.id] = box
    pc_fil = []
    cls = []
    objs = dict()
    objs_idx = dict()
    for i in range(pc.size(2)):
        in_box = False
        for box_id, box in boxes.items():
            box_corners = Box3D.box2corners3d_camcoord(box)
            box_corners_tr = [box_corners[7], box_corners[4], box_corners[5], box_corners[6], box_corners[3],
                              box_corners[0], box_corners[1], box_corners[2]]
            box_corners = np.array(box_corners_tr)
            if box_id not in bbb:
                bbb[box_id] = box_corners
            if check_points_in_box(pc[:, :3, i], box_corners):
                in_box = True
                break
        if in_box:
            pc_fil.append(pc[:, :, i].unsqueeze(2))
            cls.append(True)
            if box_id not in objs:
                objs[box_id] = []
                objs_idx[box_id] = []
            objs[box_id].append(pc[:, :, i].unsqueeze(2))
            objs_idx[box_id].append(i)
        else:
            cls.append(False)
    objs_cat = dict()
    objs_centre = dict()
    for obj_id, obj in objs.items():
        objs_cat[obj_id] = torch.cat(obj, dim=2)
        objs_centre[obj_id] = obj_centre(objs_cat[obj_id])

    if len(pc_fil) == 0:
        gt_objs_pt = None
    else:
        gt_objs_pt = torch.cat(pc_fil, dim=2)
    return gt_objs_pt, torch.tensor(cls), objs_cat, bbb, objs_idx, objs_centre


def pc_flow_mapping(pc1_wrap, pc2, f):
    pc2_wrap = []
    for i in range(pc1_wrap.size(2)):
        best_i = torch.argmin(euc_distance(pc1_wrap[:, :, i].unsqueeze(2), pc2[:, :3, :]))
        pc2_wrap.append(pc2[:, :, best_i].unsqueeze(2))
    return torch.cat(pc2_wrap, dim=2).cuda()


def check_points_in_box(points, cube3d):
    """
    cube3d  =  numpy array of the shape (8,3) with coordinates in the clockwise order. first the bottom plane is considered then the top one.
    points = array of points with shape (N, 3).

    Returns the indices of the points array which are outside the cube3d
    """
    b1, b2, b3, b4, t1, t2, t3, t4 = cube3d

    dir1 = (t1 - b1)
    size1 = np.linalg.norm(dir1)
    dir1 = dir1 / size1

    dir2 = (b2 - b1)
    size2 = np.linalg.norm(dir2)
    dir2 = dir2 / size2

    dir3 = (b4 - b1)
    size3 = np.linalg.norm(dir3)
    dir3 = dir3 / size3

    cube3d_center = (b1 + t3) / 2.0

    dir_vec = points.detach().cpu() - cube3d_center

    res1 = np.where((np.absolute(np.dot(dir_vec, dir1)) * 2) > size1)[0]
    res2 = np.where((np.absolute(np.dot(dir_vec, dir2)) * 2) > size2)[0]
    res3 = np.where((np.absolute(np.dot(dir_vec, dir3)) * 2) > size3)[0]

    res = list(set().union(res1, res2, res3))
    if res is None or len(res) == 0:
        return True
    else:
        return False
    # return


def get_gt_flow_new(pc, feature, objs_vel, odom_radar, idx, dt=0.1):
    idx0, idx1 = max(idx - 1, 0), min(idx + 1, len(odom_radar) - 1)
    ego_motion = np.zeros((4, 4))
    if idx0 != idx1:
        ego_motion = np.dot(np.linalg.inv(odom_radar[idx1]) - np.linalg.inv(odom_radar[idx0]), odom_radar[idx])
        ego_motion = ego_motion / ((idx1 - idx0) * dt)
    if pc.shape[0] >= 10:
        los = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-6)
        v_ego, _, rank, _ = np.linalg.lstsq(los[:, :2], feature[:, 1] - feature[:, 2], rcond=None)
        if rank == 2:
            ego_motion[:2, 3] = v_ego
    gt_flow = np.zeros_like(pc)
    gt_flow[:, :2] = (objs_vel + (pc @ ego_motion[:3, :3].T + ego_motion[:3, 3])[:, :2]) * dt
    return gt_flow


def get_gt_flow(lbl1, lbl2, pc1, pc1_comp):
    pc1 = pc1.permute(0, 2, 1)
    boxes = dict()
    gt_flow_pc = []
    for key, label in lbl1.items():
        box = Box3D(x=label.x,
                    y=label.y,
                    z=label.z,
                    h=label.h,
                    w=label.w,
                    l=label.l,
                    ry=label.ry)
        boxes[label.id] = box
    for i in range(pc1.size(2)):
        in_box = False
        for box_id, box in boxes.items():
            box_corners = Box3D.box2corners3d_camcoord(box)
            box_corners_tr = [box_corners[7], box_corners[4], box_corners[5], box_corners[6], box_corners[3],
                              box_corners[0], box_corners[1], box_corners[2]]
            box_corners = np.array(box_corners_tr)
            if check_points_in_box(pc1[:, :3, i], box_corners):
                if box_id in lbl2:
                    coord1 = torch.tensor([box.x, box.y, box.z]).cuda()
                    coord2 = torch.tensor([lbl2[box_id].x, lbl2[box_id].y, lbl2[box_id].z]).cuda()
                    gt_p = get_gt_flow_point(coord1, coord2, pc1[:, :3, i].unsqueeze(2))
                    gt_flow_pc.append(gt_p)
                    in_box = True
                break
        if not in_box:
            gt_flow_pc.append(pc1_comp[:, :, i].unsqueeze(2))
    return torch.cat(gt_flow_pc, dim=2)


def get_gt_flow_point(gt_coord1, gt_coord2, p):
    return p + (gt_coord2.unsqueeze(0).unsqueeze(2) - gt_coord1.unsqueeze(0).unsqueeze(2))


def motion_seg(pc1_wrap, pc1_comp):
    cls = (torch.tensor(pc1_wrap[0]).cuda() - torch.tensor(pc1_comp[0]).cuda()).pow(2).sum(dim=0).sqrt()
    cls = cls > 0.7
    return cls


def log_sinkhorn_iterations(Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iters: int) -> torch.Tensor:
    """ Perform Sinkhorn Normalization in Log-space for stability"""
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)


def log_optimal_transport(scores: torch.Tensor, alpha: torch.Tensor, iters: int) -> torch.Tensor:
    """ Perform Differentiable Optimal Transport in Log-space for stability"""
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m * one).to(scores), (n * one).to(scores)

    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)

    norm = - (ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    Z = Z - norm  # multiply probabilities by M+N
    return Z


def arange_like(x, dim: int):
    return x.new_ones(x.shape[dim]).cumsum(0) - 1  # traceable in 1.1


def mismatches(mappings_prev, mappings_curr, aff_mat, objs, gt_objs):
    fp = 0
    mismat = 0
    if mappings_prev == None:
        return 0
    # for m in mappings_prev.keys():
    for gt, mapped in mappings_curr.items():
        if gt in mappings_prev and gt in gt_objs:
            # skip low confidence objects
            aff_idx_prev = list(mappings_prev.keys()).index(gt)
            aff_idx_curr = list(mappings_curr.keys()).index(gt)
            if aff_mat[0, aff_idx_prev, aff_idx_curr] < 0.5:
                # fp += 1
                continue
            if mapped != mappings_prev[gt]:
                mismat += 1
    return mismat, fp

def get_frame_det(dets_all, frame):
    additional_info = None    

    # get 3D box
    dets = dets_all[dets_all[:, 0] == frame, 7:14]        

    dets_frame = {'dets': dets, 'info': additional_info}
    return dets_frame


def process_dets(dets):
    # convert each detection into the class Box3D 
    # inputs: 
    #     dets - a numpy array of detections in the format [[h,w,l,x,y,z,theta],...]

    dets_new = []
    for det in dets:
        det_tmp = Box3D.array2bbox_raw(det)
        dets_new.append(det_tmp)

    return dets_new


def load_dets(idx, seq, ds_path):

    all_dets_1 = []
    idx = int(idx)

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/car'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_1 += dets

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/cyclist'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_1 += dets

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/pedestrian'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_1 += dets
    
    all_dets_2 = []

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/car'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx + 1)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_2 += dets

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/cyclist'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx + 1)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_2 += dets

    seq_dets, flag = load_detection(os.path.join(ds_path, 'detection/pedestrian'), int(seq))
    dets_frame = get_frame_det(seq_dets, idx + 1)
    dets, info = dets_frame['dets'], dets_frame['info'] 
    dets = process_dets(dets)
    all_dets_2 += dets

    return all_dets_1, all_dets_2


def get_bbx_param(obj_info, transforms, sensor):
    
    ## get box in the radar/lidar coordinates
    if sensor == 'lidar':
        center = (transforms.t_lidar_camera @ np.array([obj_info[3],obj_info[4], obj_info[5], 1]))[:3]
    if sensor == 'radar':
        center = (transforms.t_radar_camera @ np.array([obj_info[3],obj_info[4], obj_info[5], 1]))[:3]
    # enlarge the box field to include points with meansure errors
    extent = np.array([obj_info[2], obj_info[1], obj_info[0]]) # l w h
    angle = [0, 0, -(obj_info[6] + np.pi / 2)]
    rot_m = R.from_euler('XYZ', angle).as_matrix()
    if sensor == 'lidar':
        rot_m = np.eye(3) @ rot_m
    if sensor == 'radar':
        rot_m = transforms.t_radar_lidar[:3,:3] @ rot_m
    center = center + rot_m[:, 2] * obj_info[0] / 2

    return center, rot_m, extent


def get_velocity(frames, centres, win, dt=0.1):
    vel = np.full((len(frames), 2), np.nan)
    disp = np.zeros(len(frames))
    num = np.zeros(len(frames))
    for i in range(len(frames)):
        m = np.abs(frames - frames[i]) <= win
        num[i] = m.sum()
        if num[i] >= 3 and frames[m][-1] - frames[m][0] >= 2:
            t = (frames[m] - frames[i]) * dt
            t = t - t.mean()
            vel[i] = (t[:, None] * (centres[m] - centres[m].mean(0))).sum(0) / (t ** 2).sum()
            disp[i] = np.linalg.norm(centres[m][-1] - centres[m][0])
        elif num[i] == 2:
            j = np.where(m)[0]
            vel[i] = (centres[j[1]] - centres[j[0]]) / ((frames[j[1]] - frames[j[0]]) * dt)
            disp[i] = np.linalg.norm(centres[j[1]] - centres[j[0]])
    return vel, disp, num


def filter_moving_boxes(lbls, transforms, odom_radar, mov_thres=0.5, static_thres=0.2):
    frames = dict()
    centres = dict()
    for i in range(len(lbls)):
        for key, label in lbls[i].items():
            centre, _, _ = get_bbx_param([label.h, label.w, label.l, label.x, label.y, label.z, label.ry], transforms[i], 'radar')
            if key not in frames:
                frames[key] = []
                centres[key] = []
            frames[key].append(i)
            centres[key].append(np.dot(odom_radar[i], np.append(centre, 1))[:2])

    states = [dict() for i in range(len(lbls))]
    vels = [dict() for i in range(len(lbls))]
    for key in frames.keys():
        f = np.array(frames[key])
        c = np.array(centres[key])
        vel, _, _ = get_velocity(f, c, 5)
        vel_long, disp, num = get_velocity(f, c, 10)
        speed = np.linalg.norm(vel, axis=1)
        speed_long = np.linalg.norm(vel_long, axis=1)
        known = ~np.isnan(speed)

        mov = known & (speed >= mov_thres) & (speed_long >= 0.5 * mov_thres) & (disp >= np.minimum(0.5, 0.5 * speed * num * 0.1))
        state = np.full(len(f), 2)
        state[known & (speed < static_thres) & ~mov] = 0
        state[mov] = 1
        state[known & ~mov & (speed_long < static_thres)] = 0
        if np.linalg.norm(c.max(0) - c.min(0)) < 1.5:
            state[state == 1] = 2

        for j, i in enumerate(f):
            if lbls[i][key].type in ['bicycle_rack', 'human_depiction']:
                state[j] = 0
            if lbls[i][key].type == 'DontCare':
                state[j] = 2
            states[i][key] = state[j]
            vels[i][key] = np.dot(odom_radar[i][:2, :2].T, vel[j])

    return states, vels
