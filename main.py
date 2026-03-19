import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from dataset import VOCDatasetWrapper
from model import BranchedDeepLab
from active_learning import compute_vi, get_coreset_distances
from train import train_with_eeprune

def main():
    print("1. Initializing Environment...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21 # PASCAL VOC: 20 classes + 1 background
    
    print("2. Downloading and Loading PASCAL VOC Dataset...")
    # This will download ~2GB of data on the first run
    dataset = VOCDatasetWrapper(root='./data', year='2012', image_set='train', 
                                download=False, img_size=(256, 256))
    
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

    print("3. Building Branched-DeepLabV3...")
    backbone = resnet50(weights='IMAGENET1K_V1') # Using pretrained ImageNet weights accelerates convergence
    
    # Create the branched model (early exit channel size for ResNet layer2 is 512)
    model = BranchedDeepLab(backbone, num_classes=num_classes, early_exit_channel=512)
    model = model.to(device)

    print("4. Simulating Active Learning Acquisition ($U \\times D$)...")
    model.eval()
    with torch.no_grad():
        images, targets, indices = next(iter(dataloader))
        images = images.to(device)
        
        early_out, final_out, features = model(images)
        early_preds = torch.argmax(early_out, dim=1)
        final_preds = torch.argmax(final_out, dim=1)
        
        # Uncertainty (VI)
        vi_scores = compute_vi(early_preds, final_preds, num_classes)
        print(f"   Sample Uncertainty Scores (VI): {vi_scores[:4].cpu().numpy()}...")

        # Diversity (Coreset) - simulating with random labeled pool features
        dummy_labeled_features = torch.randn(10, features.shape[1], features.shape[2], features.shape[3]).to(device)
        flat_unlabeled = features.view(features.size(0), -1)
        flat_labeled = dummy_labeled_features.view(dummy_labeled_features.size(0), -1)
        
        coreset_dists = get_coreset_distances(flat_unlabeled, flat_labeled)
        print(f"   Sample Diversity Scores: {coreset_dists[:4].cpu().numpy()}...")

    print("\n5. Starting EEPrune Training Loop...")
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # CRITICAL: Tell the loss function to ignore the PASCAL VOC border pixels (255)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    
    # Run the training loop for 15 epochs to see EEPrune in action
    train_with_eeprune(model, dataloader, optimizer, criterion, epochs=15, num_classes=num_classes, device=device)
    
    print("\nPipeline execution complete!")

if __name__ == "__main__":
    main()