import random

from matplotlib import pyplot as plt
from tqdm import tqdm

from models.utils.track4d_utils import obj_centre

from losses import *

def train_one_epoch(args, net, train_loader, opt, mode, ep):
    if mode == 'train':
        net.train()
    elif mode == 'val':
        net.eval()

    num_examples, total_loss, loss_items, trk_met, seg_met, flow_met = epoch(args, net, train_loader, opt=opt,
                                                                             mode=mode, ep_num=ep)

    total_loss = total_loss * 1.0 / num_examples

    for l in loss_items:
        for i in range(len(loss_items[l])):
            loss_items[l][i] = loss_items[l][i]
        loss_items[l] = np.mean(np.array(loss_items[l]))
    for key in seg_met.keys():
        seg_met[key] = seg_met[key] / num_examples
    print('segmentation: ', seg_met)
    for key in flow_met.keys():
        flow_met[key] = flow_met[key] / num_examples
    print('scene flow: ', flow_met)

    return total_loss, loss_items


def epoch(args, net, train_loader, ep_num=None, opt=None, mode='train'):
    num_examples = 0
    total_loss = 0

    if args.model == 'track4d_radar':
        loss_items = {
            'Loss': [],
            'SceneFlowLoss': [],
            'SegLoss': [],
            'TrackingLoss': []}
    else:
        raise NotImplementedError

    objects_prev = dict()

    trk_met = dict()
    seg_met = dict()
    flow_met = dict()

    pbar = tqdm(enumerate(train_loader), total=len(train_loader))
    for i, data in pbar:
        if args.model == 'track4d_radar':
            pc1, pc2, ft1, ft2, mask1, mask2, gt, index, seq, is_new_seq = data

            if is_new_seq[0]:
                objects_prev = dict()

            num_pts = int(torch.nonzero((mask1 | mask2).flatten(0, 1).any(0))[-1]) + 1
            pc1 = pc1.flatten(0, 1)[:, :num_pts].permute(0, 2, 1)[:, :3, :].cuda()
            pc2 = pc2.flatten(0, 1)[:, :num_pts].permute(0, 2, 1)[:, :3, :].cuda()
            ft1 = ft1.flatten(0, 1)[:, :num_pts].permute(0, 2, 1)[:, 0:2, :].cuda()
            ft2 = ft2.flatten(0, 1)[:, :num_pts].permute(0, 2, 1)[:, 0:2, :].cuda()
            mask1 = mask1.flatten(0, 1)[:, :num_pts].cuda()
            mask2 = mask2.flatten(0, 1)[:, :num_pts].cuda()
            gt = gt.flatten(0, 1)[:, :num_pts].permute(0, 2, 1).cuda()
            index = int(index[0, 0])

            gt_cls1 = gt[:, 0, :]
            cls_obj_id1 = gt[:, 1, :].long()
            gt_flow = pc1 + gt[:, 2:5, :]
            objs_centre1 = gt[:, 5:8, :]
            objs_size1 = gt[:, 8, :]

            batch_size = pc1.size(0)
            num_examples += batch_size

        if args.model == 'track4d_radar':
            pc1_wrap, cls, offset, size, emb, aff_mat, confs, objects = net(pc1, pc2, ft1, ft2, mask1, mask2,
                                                                          objects_prev if mode == 'eval' else None)

            cls_mask = torch.where(cls > 0.50, 1, 0)
            labelled = gt_cls1 >= 0

            seg_met_f = eval_motion_seg(cls_mask[labelled].float(), gt_cls1[labelled].float())
            for key in seg_met_f.keys():
                if key not in seg_met:
                    seg_met[key] = 0
                seg_met[key] += seg_met_f[key] * batch_size

            flow_met_f = eval_scene_flow(pc1.permute(0, 2, 1)[labelled].T.unsqueeze(0),
                                         pc1_wrap.permute(0, 2, 1)[labelled].T.unsqueeze(0),
                                         gt_flow.permute(0, 2, 1)[labelled].T.unsqueeze(0),
                                         1 - gt_cls1[labelled].unsqueeze(0))
            for key in flow_met_f.keys():
                if key not in flow_met:
                    flow_met[key] = 0
                flow_met[key] += flow_met_f[key] * batch_size

            pretrain = True if ep_num < args.pretrain_epochs else False
            # pretrain = True if ep_num // 2 == 0 else False
            # pretrain = True if ep_num // 1 == 0 else False

            loss, items = track_4d_loss(pc1, pc1_wrap, cls, offset, size, emb, gt_flow, gt_cls1, cls_obj_id1,
                                        objs_centre1, objs_size1, args.num_frames, pretrain=pretrain)
            pbar.set_postfix({key: value.item() for key, value in items.items()})

            if mode == 'eval':
                # export tracking results
                from pathlib import Path
                Path("./results/" + seq[0]).mkdir(parents=True, exist_ok=True)
                file = open("./results/" + seq[0] + '/' + str(index).zfill(5) + '.txt', 'w+')
                idx = -1
                for obj_id, obj in objects.items():
                    idx += 1
                    result_str = "NA"
                    result_str += " 1"
                    result_str += " -1"
                    result_str += " -1"
                    result_str += " " + str(float(confs[idx]))
                    result_str += " " + str(obj_id)
                    for p in obj[0, 3:6].T.tolist():
                        result_str += " " + str(p[0])
                        result_str += " " + str(p[1])
                        result_str += " " + str(p[2])
                    result_str += "\n"
                    file.writelines(result_str)
                file.close()

        if mode == 'train':
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        total_loss += loss.item() * batch_size

        for l in loss_items:
            loss_items[l].append(items[l].detach().cpu().numpy())
    return num_examples, total_loss, loss_items, trk_met, seg_met, flow_met


def plot_loss_epoch(train_items_iter, args, epoch):
    plt.clf()
    plt.plot(np.array(train_items_iter['Loss']).T, 'b')
    plt.plot(np.array(train_items_iter['SceneFlowLoss']).T, 'r')
    plt.plot(np.array(train_items_iter['SegLoss']).T, 'g')
    plt.legend(['Total', 'SceneFlowLoss', 'SegLoss'], loc='upper right')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.savefig('checkpoints/%s/loss_train_%s.png' % (args.exp_name, epoch), dpi=500)


def get_carterian_res(pc, sensor):
    ## measure resolution for r/theta/phi
    if sensor == 'radar':  # LRR30
        r_res = 0.2  # m
        theta_res = 1 * np.pi / 180  # radian
        phi_res = 1.6 * np.pi / 180  # radian

    if sensor == 'lidar':  # HDL-64E
        r_res = 0.04  # m
        theta_res = 0.4 * np.pi / 180  # radian
        phi_res = 0.08 * np.pi / 180  # radian

    res = np.array([r_res, theta_res, phi_res])
    ## x y z
    x = pc[:, 0]
    y = pc[:, 1]
    z = pc[:, 2]

    ## from xyz to r/theta/phi (range/elevation/azimuth)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = np.arcsin(z / r)
    phi = np.arctan2(y, x)

    ## compute xyz's gradient about r/theta/phi
    grad_x = np.stack((np.cos(phi) * np.cos(theta), -r * np.sin(theta) * np.cos(phi), -r * np.cos(theta) * np.sin(phi)),
                      axis=2)
    grad_y = np.stack((np.sin(phi) * np.cos(theta), -r * np.sin(phi) * np.sin(theta), r * np.cos(theta) * np.cos(phi)),
                      axis=2)
    grad_z = np.stack((np.sin(theta), r * np.cos(theta), np.zeros((np.size(x, 0), np.size(x, 1)))), axis=2)

    ## measure resolution for xyz (different positions have different resolution)
    x_res = np.sum(abs(grad_x) * res, axis=2)
    y_res = np.sum(abs(grad_y) * res, axis=2)
    z_res = np.sum(abs(grad_z) * res, axis=2)

    xyz_res = np.stack((x_res, y_res, z_res), axis=2)

    return xyz_res


def vis_temp(bbb, gt_mov_pts, i, pc1, pc1_wrap, pc2, thres_cls, objects_curr, objects, args):
    ############################################
    # for debug use
    if gt_mov_pts != None and i >= 0:
        mov_pts = pc1.permute(0, 2, 1)[:, :, thres_cls]
        fig = plt.figure()
        ax = fig.add_subplot()

        ax.scatter(pc2.detach().cpu().numpy()[0, :, 0], pc2.detach().cpu().numpy()[0, :, 2], s=1,
                   c='green', marker='.', edgecolors='none', label='pc2')
        ax.scatter(pc1.detach().cpu().numpy()[0, :, 0], pc1.detach().cpu().numpy()[0, :, 2], s=1,
                   c='blue', marker='.', edgecolors='none', label='pc1')
        for key, obj in objects.items():
            ax.scatter(obj[0, 0, :].detach().cpu().numpy(), obj[0, 2, :].detach().cpu().numpy(), marker='.', s=1,
                       c='red', edgecolors='none', label='pred_object_pt' + str(key))
            centre = obj_centre(obj[:, :3, :])[0]
            ax.text(centre[0], centre[2], str(key), alpha=0.7, size=8)

        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.legend(loc=1, prop={'size': 4}, markerscale=5)

        plt.xlim([-20, 20])
        plt.ylim([0, 35])

        plt.show()
        plt.savefig('checkpoints/%s/models/' % args.exp_name + str(i) + ".png", dpi=500)
    ##########################################################################


def eval_scene_flow(pc, pred, labels, mask):
    mask = mask.squeeze(0)
    pc = pc.cpu().numpy()
    pred = pred.cpu().detach().numpy()
    labels = labels.cpu().numpy()
    mask = mask.detach().cpu().numpy()
    error = np.sqrt(np.sum((pred - labels) ** 2, 1) + 1e-20)
    epe = np.mean(error)
    gtflow_len = np.sqrt(np.sum(labels * labels, 1) + 1e-20)

    ## obtain x y z measure resolution for each point (radar lidar)
    xyz_res_r = get_carterian_res(pc, 'radar')
    res_r = np.sqrt(np.sum(xyz_res_r, 2) + 1e-20)
    xyz_res_l = get_carterian_res(pc, 'lidar')
    res_l = np.sqrt(np.sum(xyz_res_l, 2) + 1e-20)

    ## calcualte Resolution-Normalized Error
    rn_error = error / (res_r / res_l)
    rne = np.mean(rn_error)
    mov_rne = np.sum(rn_error[:, mask == 0]) / (np.sum(mask == 0) + 1e-6)
    stat_rne = np.mean(rn_error[:, mask == 1])
    avg_rne = (mov_rne + stat_rne) / 2

    ## calculate Strict/Relaxed Accuracy Score
    sas = np.sum(np.logical_or((rn_error <= 0.10), (rn_error / gtflow_len <= 0.10))) / (
            np.size(pred, 0) * np.size(pred, 2))
    ras = np.sum(np.logical_or((rn_error <= 0.20), (rn_error / gtflow_len <= 0.20))) / (
            np.size(pred, 0) * np.size(pred, 2))

    sf_metric = {'rne': rne, '50-50 rne': avg_rne, 'mov_rne': mov_rne, 'stat_rne': stat_rne, \
                 'sas': sas, 'ras': ras, 'epe': epe}

    return sf_metric


def eval_motion_seg(pre, gt):
    pre = pre.cpu().detach().numpy()
    gt = gt.cpu().detach().numpy()
    tp = np.logical_and((pre == 1), (gt == 1)).sum() + 1e-20
    tn = np.logical_and((pre == 0), (gt == 0)).sum() + 1e-20
    fp = np.logical_and((pre == 1), (gt == 0)).sum() + 1e-20
    fn = np.logical_and((pre == 0), (gt == 1)).sum() + 1e-20
    acc = (tp + tn) / (tp + tn + fp + fn)
    sen = tp / (tp + fn)
    miou = 0.5 * (tp / (tp + fp + fn + 1e-4) + tn / (tn + fp + fn + 1e-4))
    seg_metric = {'acc': acc, 'miou': miou, 'sen': sen}

    return seg_metric


def get_cmap(n, name='hsv'):
    '''Returns a function that maps each index in 0, 1, ..., n-1 to a distinct 
    RGB color; the keyword argument name must be a standard mpl colormap name.'''
    return plt.cm.get_cmap(name, n)

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False