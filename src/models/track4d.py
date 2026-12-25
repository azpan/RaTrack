from collections import defaultdict

from utils.model_utils import *
from utils import *
from sklearn.cluster import DBSCAN
from scipy.optimize import linear_sum_assignment
# from cuml import DBSCAN as cumlDBSCAN
# import cupy as cp
import time

from models.utils.track4d_utils import log_optimal_transport, arange_like, obj_centre


class Track4D(nn.Module):

    def __init__(self, args):
        super(Track4D, self).__init__()

        self.cls_thres = args.cls_thres
        self.cluster_radius = args.cluster_radius
        self.flow_thres = args.flow_thres
        self.min_obj_points = args.min_obj_points
        self.max_age = args.max_age

        # local feature extraction
        fe_dim = 128
        self.fe_layer = PointLocalFeature(12, in_channel=9, out_channel=fe_dim)

        # feature correlation layer (previous frame)
        self.fc_layer = FeatureCorrelator(12, in_channel=fe_dim)

        # flow decoder layer (output scene flow, motion seg and object centre)
        self.fd_layer = FlowDecoder(fc_inch=fe_dim)

        self.dbscan = DBSCAN(eps=1.0, min_samples=1, metric='precomputed')
        self.affinity = Affinity(fe_dim)

        self.max_id = 0

        self.dt = 0.1
        self.kf_F = np.eye(4)
        self.kf_F[0, 2] = self.kf_F[1, 3] = self.dt
        self.kf_Q = np.diag([0.15, 0.15, 0.6, 0.6]) ** 2
        self.kf_R = np.diag([0.6, 0.6, 1.5, 1.5, 0.4]) ** 2

    def forward(self, pc1, pc2, feature1, feature2, mask1, mask2, objects_prev=None):
        output, cls, offset, size, emb = self.backbone(pc1, pc2, feature1, feature2, mask1, mask2)

        pc1_warp = pc1 + output

        objects = dict()
        aff_mat, confs = None, []
        if objects_prev is not None:
            pc1_features_warp = torch.cat((pc1_warp, pc1, output, feature1, pc1 + offset, cls.unsqueeze(1), emb), dim=1)

            mov_mask = (cls > self.cls_thres).squeeze(0) & mask1.squeeze(0)
            pc1_features_select = pc1_features_warp[:, :, mov_mask]
            objects_curr = self.clustering(pc1_features_select)

            aff_mat, confs = self.association_module(objects, objects_curr, objects_prev)

        return pc1_warp, cls, offset, size, emb, aff_mat, confs, objects

    def backbone(self, pc1, pc2, feature1, feature2, mask1, mask2):

        """
        pc1: B 3 N
        pc2: B 3 N
        feature1: B 2 N
        feature2: B 2 N

        """
        pc1 = pc1.permute(0, 2, 1)
        pc2 = pc2.permute(0, 2, 1)
        feature1 = feature1.permute(0, 2, 1)
        feature2 = feature2.permute(0, 2, 1)

        pc1_features, pc2_features = self.feature_extraction_head(feature1, feature2, pc1, pc2, mask1, mask2)

        output, cls, offset, size, emb = self.flow_head(feature1, feature2, pc1, pc1_features, pc2, pc2_features,
                                                        mask1, mask2)

        return output.permute(0, 2, 1), cls, offset.permute(0, 2, 1), size, emb.permute(0, 2, 1)

    def flow_head(self, feature1, feature2, pc1, pc1_features, pc2, pc2_features, mask1, mask2):
        # associate data from two sets
        cor_features = self.fc_layer(pc1, pc2, feature1, feature2, pc1_features, pc2_features, mask1, mask2)
        # decoding scene flow from embeddings
        output, cls, offset, size = self.fd_layer(pc1, feature1, cor_features)
        emb = self.affinity.embed(cor_features)
        return output, cls, offset, size, emb

    def feature_extraction_head(self, feature1, feature2, pc1, pc2, mask1, mask2):
        # extract local features for each point
        pc1_features = self.fe_layer(pc1, feature1, mask1)
        pc2_features = self.fe_layer(pc2, feature2, mask2)
        return pc1_features, pc2_features

    def clustering(self, pc1_features):
        objects_curr = []

        f_detached = torch.cat((pc1_features[0, 3:5, :], pc1_features[0, 6:8, :]), dim=0).detach().cpu().numpy().T
        if f_detached.shape[0] == 0:
            return []
        dist = np.linalg.norm(f_detached[:, None, :2] - f_detached[None, :, :2], axis=-1) / self.cluster_radius
        dist_flow = np.linalg.norm(f_detached[:, None, 2:] - f_detached[None, :, 2:], axis=-1) / self.flow_thres
        cluster_labels = self.dbscan.fit_predict(np.maximum(dist, dist_flow))

        for i in range(cluster_labels.max() + 1):
            if (cluster_labels == i).sum() >= self.min_obj_points:
                objects_curr.append(pc1_features[:, :, torch.from_numpy(cluster_labels == i).cuda()])

        return objects_curr

    def association_module(self, objects, objects_curr, objects_prev):
        aff_mat, m, n = self.affinity_module(objects_curr, objects_prev)
        ids = list(objects_prev.keys())
        confs = []

        dets = []
        for obj in objects_curr:
            o = obj[0].detach().cpu().numpy()
            los = o[3:5].mean(1) / max(np.linalg.norm(o[3:5].mean(1)), 1e-6)
            dets.append((np.concatenate((o[11:13].mean(1), o[6:8].mean(1) / self.dt, [np.median(o[10])])), los))

        for idx in ids:
            trk = objects_prev[idx]
            trk['x'] = self.kf_F @ trk['x']
            trk['P'] = self.kf_F @ trk['P'] @ self.kf_F.T + self.kf_Q

        matches = dict()
        if m > 0 and n > 0:
            trk_x = np.stack([objects_prev[idx]['x'] for idx in ids])
            trk_miss = np.array([objects_prev[idx]['miss'] for idx in ids])
            det_z = np.stack([z for z, los in dets])
            det_los = np.stack([los for z, los in dets])
            dist = np.linalg.norm(trk_x[:, None, :2] - det_z[None, :, :2], axis=-1)
            dist_vr = np.abs(trk_x[:, 2:] @ det_los.T - det_z[None, :, 4])
            gate = 1.5 + 0.1 * np.linalg.norm(trk_x[:, 2:], axis=1) + 0.25 * trk_miss
            cost = dist + 0.5 * dist_vr - aff_mat.detach().cpu().numpy()
            cost[(dist > gate[:, None]) | (dist_vr > 2.5)] = 1e6
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6:
                    matches[c] = ids[r]

        for idx in ids:
            if idx not in matches.values():
                objects_prev[idx]['miss'] += 1
                if objects_prev[idx]['miss'] > self.max_age:
                    objects_prev.pop(idx)

        for i in range(n):
            z, los = dets[i]
            emb = objects_curr[i][0, 15:].mean(1).detach()
            if i in matches:
                # Associate with previous frames
                trk = objects_prev[matches[i]]
                H = np.concatenate((np.eye(4), [[0, 0, los[0], los[1]]]), axis=0)
                K = trk['P'] @ H.T @ np.linalg.inv(H @ trk['P'] @ H.T + self.kf_R)
                trk['x'] = trk['x'] + K @ (z - H @ trk['x'])
                trk['P'] = (np.eye(4) - K @ H) @ trk['P']
                trk['emb'] = 0.7 * trk['emb'] + 0.3 * emb
                trk['miss'] = 0
                objects[matches[i]] = objects_curr[i]
            else:
                objects_prev[self.max_id] = {'x': z[:4], 'P': self.kf_R[:4, :4].copy(), 'emb': emb, 'miss': 0}
                objects[self.max_id] = objects_curr[i]
                self.max_id += 1
            confs.append(objects_curr[i][0, 14].mean())
        return aff_mat, confs

    def affinity_module(self, objects_curr, objects_prev):
        # Construct M(old) * N(new) affinity matrix
        m = len(objects_prev.keys())
        n = len(objects_curr)
        aff_mat = torch.zeros(m, n).cuda()
        if m != 0 and n != 0:
            obj_prev = torch.stack([obj['emb'] for obj in objects_prev.values()])
            obj_curr = torch.stack([obj_centre(obj[:, 15:, :])[0] for obj in objects_curr])
            aff_mat = self.affinity(obj_curr, obj_prev)
        return aff_mat, m, n


class Affinity(nn.Module):
    def __init__(self, in_channel, emb_dims=24):
        super(Affinity, self).__init__()
        self.emb_dims = emb_dims

        self.affinity = nn.Linear(in_channel, emb_dims)

    def embed(self, feat):
        return F.normalize(self.affinity(feat), dim=-1)

    def forward(self, *input):
        src_embedding = input[0]
        tgt_embedding = input[1]
        affinity = F.normalize(tgt_embedding, dim=-1) @ F.normalize(src_embedding, dim=-1).T
        return affinity
