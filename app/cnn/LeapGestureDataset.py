import os
import cv2
import torch
from torch.utils.data import Dataset
# import torchvision.transforms.v2.functional as F


class LeapGestureDataset(Dataset):
    def __init__(self, datadir, subjects_list):
        self.datadir = datadir
        self.subjects = subjects_list
        self.categories = ["01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb",
                           "06_index", "07_ok", "08_palm_moved", "09_c", "10_down"]
        self.samples = []
        
        # Only load images from the specified subjects
        for sub in self.subjects:
            sub_path = os.path.join(datadir, sub)
            if not os.path.isdir(sub_path): continue
                
            for cat in self.categories:
                cat_path = os.path.join(sub_path, cat)
                class_idx = self.categories.index(cat)
                if not os.path.exists(cat_path): continue
                    
                for img_name in os.listdir(cat_path):
                    self.samples.append((os.path.join(cat_path, img_name), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # sub = img_path.split(os.sep)[-3]

        # CPU quickly reads the image file (Keep num_workers > 0)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        # Apply Otsu's thresholding to turn it into pure black & white
        # if sub.startswith('c_'):
        #     _, img_binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # else:
        #     _, img_binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, img_binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Return as a standard uint8 CPU tensor
        img_tensor = torch.from_numpy(img_binary).unsqueeze(0).to(torch.float32) # Shape: (1, H, W)

        # img_tensor = F.resize(img_tensor, [64, 64])

        return img_tensor, label
