import torch
import numpy as np
import os, pandas as pd
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50
from dataset import VOCDatasetWrapper
from model import BranchedDeepLab
from train import train_with_eeprune, get_flops_saved
from active_learning import query_next_indices

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes, cycle_budget = 21, 50
    full_dataset = VOCDatasetWrapper(root='./data', download=False)
    
    results_path = "outputs/al_performance_curve.csv"
    os.makedirs("outputs", exist_ok=True)
    with open(results_path, "w") as f:
        f.write("Cycle,Labeled_Count,Final_mIoU,GFLOPs_Saved\n")

    # Seed
    all_indices = list(range(len(full_dataset)))
    np.random.shuffle(all_indices)
    labeled_indices, unlabeled_indices = all_indices[:100], all_indices[100:]
    labeled_features = torch.zeros((0, 256)).to(device) 

    for cycle in range(5):
        print(f"\n🚀 CYCLE {cycle} | Labeled: {len(labeled_indices)}")
        
        train_loader = DataLoader(Subset(full_dataset, labeled_indices), batch_size=4, shuffle=True)
        unlabeled_loader = DataLoader(Subset(full_dataset, unlabeled_indices), batch_size=4, shuffle=False)

        # 1. Init & Profile
        model = BranchedDeepLab(resnet50(weights='IMAGENET1K_V1'), num_classes, 512).to(device)
        total_gflops, saved_gflops_unit = get_flops_saved(model, device)
        
        # 2. Train
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        train_with_eeprune(model, train_loader, optimizer, torch.nn.CrossEntropyLoss(ignore_index=255), 
                           epochs=10, num_classes=num_classes, device=device, 
                           total_samples=len(full_dataset), save_dir=f"outputs/cycle_{cycle}")

        # 3. Calculate Efficiency
        df = pd.read_csv(f"outputs/cycle_{cycle}/training_log.csv")
        # Total GFLOPs saved = (Total possible samples - Active samples) * GFLOPs saved per early exit
        total_images_in_set = len(labeled_indices) * 10 # 10 epochs
        active_sum = df['Active_Samples'].sum()
        gflops_saved = (total_images_in_set - active_sum) * saved_gflops_unit
        
        with open(results_path, "a") as f:
            f.write(f"{cycle},{len(labeled_indices)},{df['Final_mIoU'].max():.4f},{gflops_saved:.2f}\n")

        # 4. Query
        new_idxs, new_feats = query_next_indices(model, unlabeled_loader, labeled_features, num_classes, device, budget=cycle_budget)
        labeled_indices.extend(new_idxs)
        labeled_features = torch.cat([labeled_features, new_feats], dim=0)
        unlabeled_indices = [i for i in unlabeled_indices if i not in new_idxs]

    print(f"\n🏁 Complete! Check {results_path} for the final performance metrics.")

if __name__ == "__main__":
    main()