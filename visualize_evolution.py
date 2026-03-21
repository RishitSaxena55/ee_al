import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet50
from model import MultiBranchDeepLab # <-- Updated import
from dataset import VOCDatasetWrapper

# PASCAL VOC Color Palette for 21 classes
def get_voc_colormap():
    colormap = np.zeros((256, 3), dtype=np.uint8)
    colors = [
        [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
        [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0],
        [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
        [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
        [0, 64, 128]
    ]
    for i, color in enumerate(colors):
        colormap[i] = color
    colormap[255] = [0, 0, 0]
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
    
    # Initialize the Dilated Backbone and Multi-Branch Architecture
    backbone = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
    model_c0 = MultiBranchDeepLab(backbone, num_classes).to(device)
    model_c4 = MultiBranchDeepLab(backbone, num_classes).to(device)
    
    # Load the saved weights (strict=False avoids thop tracking errors)
    model_c0.load_state_dict(torch.load("outputs/cycle_0/best_model.pth", map_location=device), strict=False)
    model_c4.load_state_dict(torch.load("outputs/cycle_4/best_model.pth", map_location=device), strict=False)
    
    model_c0.eval()
    model_c4.eval()

    sample_indices = [15, 42, 88] 
    
    fig, axes = plt.subplots(len(sample_indices), 4, figsize=(16, 4 * len(sample_indices)))
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    titles = ["Original Image", "Ground Truth", "Cycle 0 (Exit 5)", "Cycle 4 (Exit 5)"]
    for i, title in enumerate(titles):
        axes[0, i].set_title(title, fontsize=14, fontweight='bold', pad=15)

    print("Running inference and generating grid...")
    with torch.no_grad():
        for row, idx in enumerate(sample_indices):
            image_tensor, target_tensor, _ = dataset[idx]
            
            img_input = image_tensor.unsqueeze(0).to(device)
            target_np = target_tensor.cpu().numpy()
            
            # Unpack the 3-tuple (Notice early_logits is now a list)
            early_list_c0, _, _ = model_c0(img_input)
            early_list_c4, _, _ = model_c4(img_input)
            
            # Grab Exit 5 (index -1) from the list for the visualization
            pred_c0 = torch.argmax(early_list_c0[-1], dim=1).squeeze(0).cpu().numpy()
            pred_c4 = torch.argmax(early_list_c4[-1], dim=1).squeeze(0).cpu().numpy()
            
            img_vis = denormalize(image_tensor)
            gt_vis = decode_segmap(target_np)
            pred_c0_vis = decode_segmap(pred_c0)
            pred_c4_vis = decode_segmap(pred_c4)
            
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