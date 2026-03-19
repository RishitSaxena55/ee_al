import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import VOCSegmentation
from PIL import Image
import numpy as np

class VOCDatasetWrapper(Dataset):
    def __init__(self, root='./data', year='2012', image_set='train', download=True, img_size=(256, 256)):
        """
        Wraps the standard torchvision PASCAL VOC dataset to handle
        simultaneous image and mask resizing and tensor conversion.
        """
        self.voc_data = VOCSegmentation(root=root, year=year, image_set=image_set, download=download)
        self.img_size = img_size
        
        # Standard ImageNet normalization for the ResNet backbone
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.voc_data)

    def __getitem__(self, idx):
        img, mask = self.voc_data[idx]
        
        # 1. Resize Image and Mask
        # Image uses bilinear interpolation, Mask uses nearest neighbor to preserve class indices!
        img = img.resize(self.img_size, Image.BILINEAR)
        mask = mask.resize(self.img_size, Image.NEAREST)
        
        # 2. Convert Image to Tensor and Normalize
        img_tensor = transforms.ToTensor()(img)
        img_tensor = self.normalize(img_tensor)
        
        # 3. Convert Mask to LongTensor (no normalization, just indices)
        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.int64))
        
        return img_tensor, mask_tensor, idx