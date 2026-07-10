
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as transforms
import torchvision.transforms.v2.functional as F
from tqdm import tqdm

# Allow running this script directly (`python app/cnn/training/model_train.py`)
# by putting the repo root on sys.path so the `app` package resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.cnn import LeapGestureDataset
from app.cnn.nn import SimpleCNNv2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define the GPU Augmentation Pipeline
# RandomAffine handles rotation, translation (max 10%), and scaling (90% to 110%) all at once.
augmentations = transforms.Compose([
    # Geometric and Contrast Distortion (Simulates Glare/Blur/Shadows)
    transforms.ElasticTransform(alpha=15.0, sigma=2.0),
    transforms.ColorJitter(brightness=1.5, contrast=1.5),

    # 50% chance to flip any image horizontally
    transforms.RandomHorizontalFlip(p=0.5),

    # Advanced Affine: Rotation, Shift, and *Skewing*
    # Shear can help simulate diverse hand angles not present in the dataset.
    # transforms.RandomAffine(
    #     degrees=15, 
    #     translate=(0.1, 0.1), 
    #     scale=(0.9, 1.1)
    # )
    transforms.RandomAffine(
        degrees=25, 
        translate=(0.15, 0.15), 
        scale=(0.85, 1.15),
        shear=(-10, 10, -10, 10) # Simulates severe hand skewing
    ),

    # Ensure standard normalization at the end
    transforms.Normalize(mean=[0.0], std=[1.0])
])

# Define your strict subject groups
train_subjects = ['00', '01', '02', '03', '04', '05', '06', '07']
test_subjects = ['08', '09']

# Create separate datasets without mixing people
train_dataset = LeapGestureDataset('/home/sandeep/my_workspace/capsstone_project/leap_gest_recog_img_data', train_subjects)
test_dataset = LeapGestureDataset('/home/sandeep/my_workspace/capsstone_project/leap_gest_recog_img_data', test_subjects)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Initialize the Model and move it to GPU
model = SimpleCNNv2(in_channels=1, num_classes=10)
model = model.to(device)

# Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=0.001)

# The Training Loop
epochs = 20

for epoch in range(epochs):
    model.train() # Set model to training mode (enables dropout)
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch"):
        # Ship the entire batch of raw images to GPU at once!
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Perform Blazing Fast Normalization in parallel
        images = F.resize(images, [64, 64]) / 255.0

        # Only augment during training, never during testing/evaluation
        images = augmentations(images)

        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        # Track training statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = (correct / total) * 100
    print(f"-> Epoch [{epoch+1}/{epochs}] Final - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%\n")

print("Training Complete!")

MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/cnn_gesture_model_new.pth"
torch.save(model.state_dict(), MODEL_PATH)
print(f"Model successfully saved to '{MODEL_PATH}'")

# --- 7. EVALUATION LOOP ---
model.eval() 
test_correct = 0
test_total = 0

# Also use tqdm for evaluation tracking
with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating Test Set"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        images = F.resize(images, [64, 64]) / 255.0
        
        outputs = model(images)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

test_acc = (test_correct / test_total) * 100
print(f"\nFinal Test Accuracy on unseen subjects: {test_acc:.2f}%")