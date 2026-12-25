import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm;
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    dist = torch.maximum(dist, torch.zeros(dist.size()).cuda())
    return dist


def index_points(points, idx):
    """

    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, C]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def knn_point(nsample, xyz, new_xyz, mask, new_mask):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
        mask: valid points, [B, N]
        new_mask: valid query points, [B, S]
    Return:
        group_idx: grouped points index, [B, S, nsample]
        group_mask: valid neighbours, [B, S, nsample]
    """
    dists = torch.cdist(new_xyz, xyz)
    dists = dists.masked_fill(~(new_mask.unsqueeze(2) & mask.unsqueeze(1)), float('inf'))
    dists, group_idx = torch.topk(dists, min(nsample, xyz.shape[1]), dim=-1, largest=False)
    return group_idx, torch.isfinite(dists)


class LocalAttention(nn.Module):
    def __init__(self, in_channel, att_channel, rel_channel, nhead, dropout):
        super(LocalAttention, self).__init__()
        self.nhead = nhead
        self.norm1 = nn.LayerNorm(in_channel)
        self.q = nn.Linear(in_channel, att_channel)
        self.k = nn.Linear(in_channel, att_channel)
        self.v = nn.Linear(in_channel, att_channel)
        self.rel_v = nn.Linear(rel_channel, att_channel)
        self.rel_b = nn.Linear(rel_channel, nhead)
        self.proj = nn.Linear(att_channel, in_channel)
        self.norm2 = nn.LayerNorm(in_channel)
        self.mlp = nn.Sequential(nn.Linear(in_channel, 2 * in_channel), nn.GELU(),
                                 nn.Linear(2 * in_channel, in_channel))
        self.drop = nn.Dropout(dropout)

    def forward(self, points, ctx, idx, rel, mask):
        B, N, K = idx.shape
        ctx = self.norm1(ctx)
        q = self.q(self.norm1(points)).view(B, N, 1, self.nhead, -1)
        k = index_points(self.k(ctx), idx).view(B, N, K, self.nhead, -1)
        att = (q * k).sum(-1) / math.sqrt(k.shape[-1]) + self.rel_b(rel)
        att = att.masked_fill(~mask.unsqueeze(-1), float('-inf')).softmax(dim=2)
        v = (index_points(self.v(ctx), idx) + self.rel_v(rel)).view(B, N, K, self.nhead, -1)
        new_points = (att.unsqueeze(-1) * v).sum(2).view(B, N, -1)
        points = points + self.drop(self.proj(new_points))
        return points + self.drop(self.mlp(self.norm2(points)))


class PointLocalFeature(nn.Module):
    def __init__(self, nsample, in_channel, out_channel, dropout=0.1):
        super(PointLocalFeature, self).__init__()
        self.nsample = nsample
        self.embed = nn.Sequential(nn.Linear(in_channel, out_channel), nn.GELU(), nn.Linear(out_channel, out_channel))
        self.rel_mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 32))
        self.att = nn.ModuleList()
        for l in range(2):
            self.att.append(LocalAttention(out_channel, 48, 32, 4, dropout))

    def forward(self, xyz, features, mask):

        los = F.normalize(xyz, dim=-1)
        rcs = (features[..., 0].clamp(-60, 40) + 10.0) / 20.0
        vr = features[..., 1].clamp(-15, 15)
        points = torch.stack((xyz[..., 0] / 50.0, xyz[..., 1] / 25.0, xyz[..., 2] / 5.0,
                              xyz[..., :2].norm(dim=-1) / 50.0, rcs, vr / 5.0, torch.tanh(features[..., 1] * 2.0),
                              vr * los[..., 0] / 5.0, vr * los[..., 1] / 5.0), dim=-1)

        knn_idx, knn_mask = knn_point(self.nsample, xyz[..., :2], xyz[..., :2], mask, mask)
        knn_mask = knn_mask | ~mask.unsqueeze(-1)
        direction_xyz = index_points(xyz, knn_idx) - xyz.unsqueeze(2)
        rel = torch.cat((direction_xyz / 2.0, direction_xyz[..., :2].norm(dim=-1, keepdim=True) / 2.0,
                         (index_points(vr.unsqueeze(-1), knn_idx) - vr[:, :, None, None]) / 2.0,
                         index_points(rcs.unsqueeze(-1), knn_idx) - rcs[:, :, None, None]), dim=-1)
        rel = self.rel_mlp(rel)

        new_points = self.embed(points)
        for att in self.att:
            new_points = att(new_points, new_points, knn_idx, rel, knn_mask)

        return new_points


class FeatureCorrelator(nn.Module):
    def __init__(self, nsample, in_channel, dropout=0.1):
        super(FeatureCorrelator, self).__init__()
        self.nsample = nsample
        self.age_emb = nn.Embedding(2, in_channel)
        self.rel_mlp = nn.Sequential(nn.Linear(14, 32), nn.GELU(), nn.Linear(32, 32))
        self.att = nn.ModuleList()
        for l in range(3):
            self.att.append(LocalAttention(in_channel, 48, 32, 4, dropout))
        self.norm = nn.LayerNorm(in_channel)
        self.fuse = nn.Sequential(nn.Linear(2 * in_channel, in_channel), nn.GELU())

    def forward(self, pc1, pc2, feature1, feature2, points1, points2, mask1, mask2, dt=0.1):
        """
        Input:
            pc1: input points position data, [B, N1, C]
            pc2: input points position data of the previous frame, [B, N2, C]
            feature1: input points RCS and radial velocity, [B, N1, 2]
            feature2: input points RCS and radial velocity, [B, N2, 2]
            points1: input points data, [B, N1, D]
            points2: input points data, [B, N2, D]
        Return:
            new_points: points feature data, [B, N1, D]
        """
        B, N1, C = pc1.shape
        _, N2, _ = pc2.shape

        rcs1 = (feature1[..., 0].clamp(-60, 40) + 10.0) / 20.0
        rcs2 = (feature2[..., 0].clamp(-60, 40) + 10.0) / 20.0
        vr1 = feature1[..., 1].clamp(-15, 15)
        vr2 = feature2[..., 1].clamp(-15, 15)

        pc2_warp = pc2[..., :2] + F.normalize(pc2, dim=-1)[..., :2] * (vr2 * dt).unsqueeze(-1)

        knn_idx1, knn_mask1 = knn_point(self.nsample, pc1[..., :2], pc1[..., :2], mask1, mask1)
        knn_idx2, knn_mask2 = knn_point(self.nsample, pc2_warp, pc1[..., :2], mask2, mask1)
        knn_idx = torch.cat((knn_idx1, knn_idx2 + N1), dim=-1)
        knn_mask = torch.cat((knn_mask1, knn_mask2), dim=-1) | ~mask1.unsqueeze(-1)

        xyz = torch.cat((pc1, pc2), dim=1)
        xyz_warp = torch.cat((pc1[..., :2], pc2_warp), dim=1)
        vr = torch.cat((vr1, vr2), dim=1).unsqueeze(-1)
        rcs = torch.cat((rcs1, rcs2), dim=1).unsqueeze(-1)
        age = torch.cat((torch.zeros_like(vr1), torch.ones_like(vr2) * dt), dim=1).unsqueeze(-1)

        direction_xyz = index_points(xyz, knn_idx) - pc1.unsqueeze(2)
        direction_warp = index_points(xyz_warp, knn_idx) - pc1[..., :2].unsqueeze(2)
        neighbor_age = index_points(age, knn_idx)
        rate = torch.where(neighbor_age > 0, 1.0 / neighbor_age.clamp(min=dt), torch.zeros_like(neighbor_age))
        rel = torch.cat((direction_xyz[..., :2] / 2.0, direction_warp / 2.0, direction_xyz[..., 2:] / 2.0,
                         direction_xyz[..., :2].norm(dim=-1, keepdim=True) / 2.0,
                         direction_warp.norm(dim=-1, keepdim=True) / 2.0,
                         (index_points(vr, knn_idx) - vr1[:, :, None, None]) / 2.0, neighbor_age / 0.3,
                         index_points(rcs, knn_idx) - rcs1[:, :, None, None],
                         (-direction_xyz[..., :2] * rate / 5.0).clamp(-4, 4),
                         (-direction_warp * rate / 5.0).clamp(-4, 4)), dim=-1)
        rel = self.rel_mlp(rel)

        new_points = points1 + self.age_emb.weight[0]
        points2 = points2 + self.age_emb.weight[1]
        for att in self.att:
            new_points = att(new_points, torch.cat((new_points, points2), dim=1), knn_idx, rel, knn_mask)
        new_points = self.norm(new_points)

        # concat local and global features
        gfeat = new_points.masked_fill(~mask1.unsqueeze(-1), float('-inf')).max(dim=1)[0]
        gfeat = torch.where(torch.isfinite(gfeat), gfeat, torch.zeros_like(gfeat))
        new_points = self.fuse(torch.cat((new_points, gfeat.unsqueeze(1).expand(B, N1, gfeat.shape[-1])), dim=-1))

        return new_points


class FlowDecoder(nn.Module):
    def __init__(self, fc_inch):
        super(FlowDecoder, self).__init__()
        # scene flow predictor
        self.fp = FlowPredictor(in_channel=fc_inch)
        self.cp = ClsPredictor(in_channel=fc_inch)
        self.off = nn.Linear(fc_inch, 3)
        self.size = nn.Linear(fc_inch, 1)
        nn.init.zeros_(self.off.weight)
        nn.init.zeros_(self.off.bias)
        nn.init.zeros_(self.size.weight)
        nn.init.zeros_(self.size.bias)

    def forward(self, pc1, feature1, new_features):

        cls = self.cp(new_features)
        output = self.fp(pc1, feature1, new_features)
        offset = self.off(new_features)
        size = self.size(new_features).squeeze(2)

        return output, cls, offset, size


class FlowPredictor(nn.Module):
    def __init__(self, in_channel, dt=0.1):
        super(FlowPredictor, self).__init__()
        self.dt = dt
        self.linear = nn.Linear(in_channel, 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, pc, feature, feat):

        los = F.normalize(pc[..., :2], dim=-1)
        tan = torch.stack((-los[..., 1], los[..., 0]), dim=-1)
        res = self.linear(feat)
        output = (feature[..., 1:2] + res[..., :1]) * los + res[..., 1:] * tan
        output = torch.cat((output, torch.zeros_like(output[..., :1])), dim=-1) * self.dt

        return output


class ClsPredictor(nn.Module):
    def __init__(self, in_channel):
        super(ClsPredictor, self).__init__()
        self.linear = nn.Linear(in_channel, 1)
        self.sig = nn.Sigmoid()

    def forward(self, feat):

        output = self.linear(feat)
        output = self.sig(output)

        return output.squeeze(2)
