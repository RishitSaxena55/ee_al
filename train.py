import csv
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from thop import profile 

def calculate_miou(pred, target, num_classes, ignore_index=255):
    ious = []
    valid_mask = target != ignore_index
    for cls in range(num_classes):
        pred_inds = (pred == cls) & valid_mask
        target_inds = (target == cls) & valid_mask
        intersection = (pred_inds & target_inds).long().sum().item()
        union = (pred_inds | target_inds).long().sum().item()
        if union > 0:
            ious.append(intersection / union)
    return sum(ious) / len(ious) if ious else 0.0

def get_flops_saved(model, device):
    """Calculates GFLOPs. Proxy: Exiting at Exit 5 saves ~35% of total FLOPs."""
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    total_flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
    saved_per_sample = total_flops * 0.35 
    return total_flops / 1e9, saved_per_sample / 1e9

def train_with_eeprune(model, dataloader, optimizer, criterion, epochs, num_classes, device, total_samples, save_dir="outputs"):
    model.train()
    os.makedirs(save_dir, exist_ok=True)
    log_file = open(os.path.join(save_dir, "training_log.csv"), mode='w', newline='')
    csv_writer = csv.writer(log_file)
    # Early_mIoU tracks the deepest early exit (Exit 5)
    csv_writer.writerow(["Epoch", "Avg_Loss", "Early_mIoU", "Final_mIoU", "Active_Samples"])
    
    active_samples = torch.ones(total_samples, dtype=torch.bool)
    tau_miou, tau_conf = 0.85, 0.90
    best_loss = float('inf')

    for epoch in range(epochs):
        epoch_loss, early_miou_acc, final_miou_acc, samples_count = 0.0, 0.0, 0.0, 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs-1}", leave=False)
        
        for images, targets, indices in pbar:
            mask = active_samples[indices]
            if not mask.any(): continue 
            
            imgs_active, tgts_active, idxs_active = images[mask].to(device), targets[mask].to(device), indices[mask]
            
            optimizer.zero_grad()
            # Unpack the new 3-tuple output (early_logits is a LIST of 5 tensors)
            early_logits_list, final_logits, _ = model(imgs_active)
            
            # 1. Final Exit Cross-Entropy
            l_final = criterion(final_logits, tgts_active)
            
            # 2. Multi-Branch Early CE & Knowledge Distillation
            T = 2.0 
            soft_final = F.softmax(final_logits.detach() / T, dim=1)
            
            l_early_total = 0.0
            l_distill_total = 0.0
            
            for e_logits in early_logits_list:
                l_early_total += criterion(e_logits, tgts_active)
                log_soft_early = F.log_softmax(e_logits / T, dim=1)
                l_distill_total += F.kl_div(log_soft_early, soft_final, reduction='mean') * (T**2) * num_classes

            num_branches = len(early_logits_list)
            l_early_avg = l_early_total / num_branches
            l_distill_avg = l_distill_total / num_branches
            
            # Combined Loss Function
            loss = 0.5 * l_final + 0.3 * l_early_avg + 0.2 * l_distill_avg
            loss.backward()
            
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Metrics: Track Final Exit vs Exit 5 (the deepest early exit)
            deepest_early_logits = early_logits_list[-1]
            with torch.no_grad():
                e_preds = torch.argmax(deepest_early_logits, dim=1)
                f_preds = torch.argmax(final_logits, dim=1)
                for i in range(len(imgs_active)):
                    early_miou_acc += calculate_miou(e_preds[i], tgts_active[i], num_classes)
                    final_miou_acc += calculate_miou(f_preds[i], tgts_active[i], num_classes)
            
            epoch_loss += loss.item()
            samples_count += len(imgs_active)
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
            # EEPrune Logic (Using Exit 5's confidence and mIoU)
            if epoch > 5:
                with torch.no_grad():
                    conf = torch.softmax(deepest_early_logits, dim=1).max(dim=1)[0].mean().item()
                    for i in range(len(imgs_active)):
                        if conf > tau_conf and calculate_miou(e_preds[i], tgts_active[i], num_classes) > tau_miou:
                            active_samples[idxs_active[i]] = False

        avg_loss = epoch_loss / max(1, len(dataloader))
        csv_writer.writerow([epoch, avg_loss, early_miou_acc/samples_count, final_miou_acc/samples_count, active_samples.sum().item()])
        log_file.flush()
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            
    log_file.close()