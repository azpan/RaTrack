from models.utils.track4d_utils import euc_distance
from utils.model_utils import *
import torch.nn as nn
import torch.nn.functional as F

def track_4d_loss(pc1, pc1_wrap, cls, offset, size, emb, gt_flow, gt_cls, gt_objs, objs_centre, objs_size, num_frames, pretrain=False):
    sf_loss = flow_loss(pc1_wrap, gt_flow, gt_cls)

    trk_loss = affinity_loss(emb, gt_cls, gt_objs, num_frames)
    seg_loss = motion_seg_loss(cls, gt_cls)
    obj_loss = object_loss(offset, size, objs_centre, objs_size, gt_cls)

    total_loss = 0.5 * sf_loss + 0.2 * trk_loss + 1 * seg_loss + 1 * obj_loss
    if pretrain:
        total_loss = 0 + 0 + seg_loss
    items = {
        'Loss': total_loss,
        'SceneFlowLoss': sf_loss,
        'TrackingLoss': trk_loss,
        'SegLoss': seg_loss
    }
    return total_loss, items

def affinity_loss(emb, gt_cls, gt_objs, num_frames, tau=0.1):
    emb = emb.permute(0, 2, 1)
    mask = (gt_cls == 1) & (gt_objs >= 0)
    if mask.sum() == 0:
        return emb.sum() * 0
    frame = torch.arange(emb.size(0)).cuda().unsqueeze(1).expand_as(gt_objs)
    objs, inv = torch.unique(frame[mask] * 1000000 + gt_objs[mask], return_inverse=True)
    obj_emb = torch.zeros(len(objs), emb.size(2)).cuda().index_add_(0, inv, emb[mask])
    obj_emb = F.normalize(obj_emb, dim=-1)
    obj_frame = torch.div(objs, 1000000, rounding_mode='floor')
    obj_id = objs % 1000000
    obj_win = torch.div(obj_frame, num_frames, rounding_mode='floor')

    cand = (obj_win[:, None] == obj_win[None, :]) & (obj_frame[:, None] != obj_frame[None, :])
    aff_gt = cand & (obj_id[:, None] == obj_id[None, :])
    if not aff_gt.any():
        return emb.sum() * 0
    aff_mat = (obj_emb @ obj_emb.T / tau).masked_fill(~cand, float('-inf'))
    aff_mat = aff_mat - torch.logsumexp(aff_mat, dim=1, keepdim=True)
    loss = -(aff_mat.masked_fill(~aff_gt, 0.0)).sum(1) / aff_gt.sum(1).clamp(min=1)

    return loss[aff_gt.any(1)].mean()

def flow_loss(pc1_wrap, gt_flow, gt_cls, dt=0.1):
    sc_loss = F.smooth_l1_loss(pc1_wrap[:, :2] / dt, gt_flow[:, :2] / dt, beta=0.5, reduction='none').sum(dim=1)
    loss_mov = (sc_loss * (gt_cls == 1)).sum() / (gt_cls == 1).sum().clamp(min=1)
    loss_static = (sc_loss * (gt_cls == 0)).sum() / (gt_cls == 0).sum().clamp(min=1)
    return loss_mov + loss_static

def object_loss(offset, size, objs_centre, objs_size, gt_cls):
    loss_centre = F.smooth_l1_loss(offset, objs_centre, beta=0.5, reduction='none').sum(dim=1)
    loss_centre = (loss_centre * (gt_cls == 1)).sum() / (gt_cls == 1).sum().clamp(min=1)

    loss_size = F.smooth_l1_loss(size, torch.log(objs_size.clamp(min=0.1)), beta=0.2, reduction='none')
    loss_size = (loss_size * (objs_size > 0)).sum() / (objs_size > 0).sum().clamp(min=1)
    return loss_centre + 0.5 * loss_size

def motion_seg_loss(pred_cls, gt_cls):

    true_mask = gt_cls == 1
    false_mask = gt_cls == 0
    mask = (true_mask | false_mask).float()

    pred_cls = pred_cls.float().cuda()
    gt_cls = true_mask.float().cuda()

    bec = nn.BCELoss(weight=1 + gt_cls, reduction='none')

    loss_bce = (bec(pred_cls, gt_cls) * mask).sum() / mask.sum().clamp(min=1)
    loss_dice = 1 - (2 * (pred_cls * gt_cls * mask).sum() + 1) / ((pred_cls * mask).sum() + (gt_cls * mask).sum() + 1)
    return loss_bce + 0.5 * loss_dice
