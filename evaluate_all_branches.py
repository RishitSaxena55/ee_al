import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50
from dataset import VOCDatasetWrapper
from model import MultiBranchDeepLab
from train import calculate_miou
from tqdm import tqdm

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21
    
    print("Loading dataset...")
    full_dataset = VOCDatasetWrapper(root='./data', download=False)
    
    # We use a fixed subset of 200 images for a fast, standardized evaluation
    np.random.seed(42)
    eval_indices = np.random.choice(range(len(full_dataset)), 200, replace=False)
    eval_loader = DataLoader(Subset(full_dataset, eval_indices), batch_size=8, shuffle=False)

    print("Initializing Model...")
    backbone = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
    model = MultiBranchDeepLab(backbone, num_classes).to(device)
    
    # Load the best model from the final AL Cycle
    model_path = "outputs/cycle_4/best_model.pth"
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.eval()

    # Trackers for all 6 exits (5 Early + 1 Final)
    miou_accumulators = [0.0] * 6 
    total_samples = 0

    print(f"Evaluating all branches on {len(eval_indices)} images...")
    with torch.no_grad():
        for images, targets, _ in tqdm(eval_loader, desc="Evaluation"):
            images, targets = images.to(device), targets.to(device)
            
            # Forward pass
            early_logits_list, final_logits, _ = model(images)
            
            # Combine all logits into a single list (Exit 1 through Final)
            all_logits = early_logits_list + [final_logits]
            
            for i in range(len(images)):
                for exit_idx, logits in enumerate(all_logits):
                    pred = torch.argmax(logits[i].unsqueeze(0), dim=1).squeeze(0)
                    miou_accumulators[exit_idx] += calculate_miou(pred, targets[i], num_classes)
            
            total_samples += len(images)

    # Calculate final averages
    final_mious = [acc / total_samples for acc in miou_accumulators]
    
    # Print the final research table
    print("\n" + "="*40)
    print("🏆 PER-BRANCH EVALUATION RESULTS 🏆")
    print("="*40)
    print(f"Exit 1 (Early) : {final_mious[0]:.4f} mIoU")
    print(f"Exit 2 (Early) : {final_mious[1]:.4f} mIoU")
    print(f"Exit 3 (Early) : {final_mious[2]:.4f} mIoU")
    print(f"Exit 4 (Early) : {final_mious[3]:.4f} mIoU")
    print(f"Exit 5 (Early) : {final_mious[4]:.4f} mIoU")
    print("-" * 40)
    print(f"Final Exit     : {final_mious[5]:.4f} mIoU")
    print("="*40)

if __name__ == "__main__":
    main()