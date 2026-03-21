import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50
from dataset import VOCDatasetWrapper
from model import MultiBranchDeepLab
from tqdm import tqdm

VOC_CLASSES = [
    'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 
    'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 
    'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21
    
    full_dataset = VOCDatasetWrapper(root='./data', download=False)
    # Use a fixed subset for evaluation
    np.random.seed(42)
    eval_indices = np.random.choice(range(len(full_dataset)), 200, replace=False)
    eval_loader = DataLoader(Subset(full_dataset, eval_indices), batch_size=8, shuffle=False)

    backbone = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
    model = MultiBranchDeepLab(backbone, num_classes).to(device)
    model.load_state_dict(torch.load("outputs/cycle_4/best_model.pth", map_location=device), strict=False)
    model.eval()

    # Trackers for Intersection and Union per class
    intersections = torch.zeros(num_classes).to(device)
    unions = torch.zeros(num_classes).to(device)

    print("Running class-wise evaluation on Cycle 4 model...")
    with torch.no_grad():
        for images, targets, _ in tqdm(eval_loader):
            images, targets = images.to(device), targets.to(device)
            _, final_logits, _ = model(images)
            preds = torch.argmax(final_logits, dim=1)
            
            valid_mask = targets != 255
            for cls in range(num_classes):
                pred_inds = (preds == cls) & valid_mask
                target_inds = (targets == cls) & valid_mask
                intersections[cls] += (pred_inds & target_inds).sum()
                unions[cls] += (pred_inds | target_inds).sum()

    ious = (intersections / (unions + 1e-6)).cpu().numpy()
    
    print("\n" + "="*40)
    print(f"{'Class':<15} | {'IoU':<10}")
    print("="*40)
    for cls_name, iou in zip(VOC_CLASSES, ious):
        print(f"{cls_name:<15} | {iou:.4f}")
    print("="*40)
    print(f"Mean IoU        | {np.mean(ious):.4f}")

if __name__ == "__main__":
    main()