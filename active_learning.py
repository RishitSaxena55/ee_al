import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

def compute_vi(pred_early, pred_final, num_classes):
    batch_size = pred_early.size(0)
    vi_scores = torch.zeros(batch_size, device=pred_early.device)
    for i in range(batch_size):
        pe, pf = pred_early[i].flatten(), pred_final[i].flatten()
        joint_hist = torch.bincount(pe * num_classes + pf, minlength=num_classes**2).float()
        prob = joint_hist / joint_hist.sum()
        p_e, p_f = prob.view(num_classes, num_classes).sum(1), prob.view(num_classes, num_classes).sum(0)
        h_joint = -torch.sum(prob[prob > 0] * torch.log2(prob[prob > 0]))
        h_e = -torch.sum(p_e[p_e > 0] * torch.log2(p_e[p_e > 0]))
        h_f = -torch.sum(p_f[p_f > 0] * torch.log2(p_f[p_f > 0]))
        vi_scores[i] = 2 * h_joint - h_e - h_f
    return vi_scores

def get_coreset_distances(unlabeled_feats, labeled_feats):
    if labeled_feats.shape[0] == 0:
        return torch.ones(unlabeled_feats.shape[0], device=unlabeled_feats.device)
    dist_matrix = torch.cdist(unlabeled_feats, labeled_feats)
    return torch.min(dist_matrix, dim=1)[0]

def query_next_indices(model, unlabeled_loader, labeled_features, num_classes, device, budget=50):
    model.eval()
    all_vi, all_idxs, all_feats = [], [], []

    # Added tqdm for visibility during the Query phase
    pbar = tqdm(unlabeled_loader, desc="🔍 Scoring Unlabeled Pool (U x D)")
    with torch.no_grad():
        for imgs, _, idxs in pbar:
            imgs = imgs.to(device)
            early_logits_list , final_logits, feats = model(imgs)
            vi = compute_vi(early_logits_list[-1].argmax(1), final_logits.argmax(1), num_classes)
            avg_feats = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
            all_vi.extend(vi.cpu().numpy())
            all_idxs.extend(idxs.numpy())
            all_feats.append(avg_feats)

    all_feats = torch.cat(all_feats, dim=0)
    core_dists = get_coreset_distances(all_feats, labeled_features)
    scores = np.array(all_vi) * core_dists.cpu().numpy()
    top_subset_idxs = np.argsort(scores)[-budget:]
    
    return [all_idxs[i] for i in top_subset_idxs], all_feats[top_subset_idxs].to(device)