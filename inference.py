import torch
import matplotlib.pyplot as plt
import numpy as np
from dataset import VOCDatasetWrapper
from model import BranchedDeepLab
from torchvision.models import resnet50

def visualize():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21
    
    # 1. Load Model
    backbone = resnet50()
    model = BranchedDeepLab(backbone, num_classes=num_classes, early_exit_channel=512)
    model.load_state_dict(torch.load("outputs/best_model.pth", map_location=device))
    model.to(device).eval()

    # 2. Load Sample
    dataset = VOCDatasetWrapper(root='./data', image_set='val', download=False)
    img, mask, _ = dataset[np.random.randint(len(dataset))]
    
    # 3. Inference
    with torch.no_grad():
        input_tensor = img.unsqueeze(0).to(device)
        early_out, final_out, _ = model(input_tensor)
        
        early_pred = torch.argmax(early_out, dim=1).squeeze(0).cpu().numpy()
        final_pred = torch.argmax(final_out, dim=1).squeeze(0).cpu().numpy()

    # 4. Plotting
    images = [img.permute(1,2,0).numpy(), mask.numpy(), early_pred, final_pred]
    titles = ["Original Image", "Ground Truth", "Early Exit Prediction", "Final Exit Prediction"]
    
    plt.figure(figsize=(16, 4))
    for i in range(4):
        plt.subplot(1, 4, i+1)
        # Normalize original image for viewing
        display_img = images[i]
        if i == 0:
            display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min())
        
        plt.imshow(display_img)
        plt.title(titles[i])
        plt.axis('off')
    
    plt.savefig('outputs/inference_sample.png')
    print("Inference visualization saved as 'outputs/inference_sample.png'")

if __name__ == "__main__":
    visualize()