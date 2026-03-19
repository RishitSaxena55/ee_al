import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet50
from model import BranchedDeepLab
from dataset import VOCDatasetWrapper

# PASCAL VOC Color Palette for 21 classes (plus 255 for background/ignore)
def get_voc_colormap():
    colormap = np.zeros((256, 3), dtype=np.uint8)
    # Standard VOC colors for classes 0-20
    colors = [
        [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
        [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0],
        [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
        [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
        [0, 64, 128]
    ]
    for i, color in enumerate(colors):
        colormap[i] = color
    colormap[255] = [0, 0, 0] # Ignore index mapped to black
    return colormap

def decode_segmap(image, num_classes=21):
    colormap = get_voc_colormap()
    r = np.zeros_like(image).astype(np.uint8)
    g = np.zeros_like(image).astype(np.uint8)
    b = np.zeros_like(image).astype(np.uint8)
    for l in range(0, num_classes):
        idx = image == l
        r[idx] = colormap[l, 0]
        g[idx] = colormap[l, 1]
        b[idx] = colormap[l, 2]
    return np.stack([r, g, b], axis=2)

def denormalize(tensor):
    # Reverses ImageNet normalization so the original image looks normal to the human eye
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return img

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21
    
    print("Loading dataset and models...")
    dataset = VOCDatasetWrapper(root='./data', download=False)
    
    # Initialize the architecture
    backbone = resnet50(weights=None)
    model_c0 = BranchedDeepLab(backbone, num_classes, 512).to(device)
    model_c4 = BranchedDeepLab(backbone, num_classes, 512).to(device)
    
    # Load the saved weights (ignoring the 'thop' GFLOPs tracking artifacts)
    model_c0.load_state_dict(torch.load("outputs/cycle_0/best_model.pth", map_location=device), strict=False)
    model_c4.load_state_dict(torch.load("outputs/cycle_4/best_model.pth", map_location=device), strict=False)
    
    model_c0.eval()
    model_c4.eval()

    # Select 3 fixed images to visualize (you can change these indices to find interesting ones)
    sample_indices = [15, 42, 88] 
    
    fig, axes = plt.subplots(len(sample_indices), 4, figsize=(16, 4 * len(sample_indices)))
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    # Headers
    titles = ["Original Image", "Ground Truth", "Cycle 0 (Early Exit)", "Cycle 4 (Early Exit)"]
    for i, title in enumerate(titles):
        axes[0, i].set_title(title, fontsize=14, fontweight='bold', pad=15)

    print("Running inference and generating grid...")
    with torch.no_grad():
        for row, idx in enumerate(sample_indices):
            image_tensor, target_tensor, _ = dataset[idx]
            
            # Prepare inputs
            img_input = image_tensor.unsqueeze(0).to(device)
            target_np = target_tensor.cpu().numpy()
            
            # Inference
            early_logits_c0, _, _ = model_c0(img_input)
            early_logits_c4, _, _ = model_c4(img_input)
            
            # Get predictions (argmax)
            pred_c0 = torch.argmax(early_logits_c0, dim=1).squeeze(0).cpu().numpy()
            pred_c4 = torch.argmax(early_logits_c4, dim=1).squeeze(0).cpu().numpy()
            
            # Format images for plotting
            img_vis = denormalize(image_tensor)
            gt_vis = decode_segmap(target_np)
            pred_c0_vis = decode_segmap(pred_c0)
            pred_c4_vis = decode_segmap(pred_c4)
            
            # Plot
            display_images = [img_vis, gt_vis, pred_c0_vis, pred_c4_vis]
            for col, vis in enumerate(display_images):
                axes[row, col].imshow(vis)
                axes[row, col].axis('off')

    plt.tight_layout()
    save_path = "outputs/evolution_grid.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"🚀 Visual evolution grid saved to '{save_path}'")

if __name__ == "__main__":
    main()