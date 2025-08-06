"""
Script to train the classifier model for floor plan analysis
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import copy
import timm

from floorplan_analyzer.models.vision_encoder import create_vision_encoder


def train_model(data_dir, model_save_path, model_type="clip", num_epochs=30, batch_size=64):
    """
    Train the classifier model
    
    Args:
        data_dir: Directory containing the dataset
        model_save_path: Path to save the trained model
        model_type: Model type (clip or resnet)
        num_epochs: Number of training epochs
        batch_size: Batch size
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Get class names
    class_names = train_dataset.classes
    print(f"Classes: {class_names}")
    
    # Create model
    if model_type == "resnet":
        from torchvision import models
        model = models.resnet18(pretrained=True)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
    else:  # clip
        model = create_vision_encoder(class_names)
    
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    if model_type == "resnet":
        # Optimizer for ResNet
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    else:
        # Optimizer for CLIP model
        # First train only the FC layer
        optimizer_fc = optim.Adam(model.fc.parameters(), lr=0.001)
        # Then train all layers
        optimizer_all = optim.Adam([
            {'params': model.base.parameters(), 'lr': 1e-5},
            {'params': model.projection.parameters(), 'lr': 1e-4},
            {'params': model.fc.parameters(), 'lr': 1e-3}
        ])
    
    # Training loop
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 10)
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        # Choose optimizer based on epoch
        if model_type == "resnet":
            current_optimizer = optimizer
        else:
            current_optimizer = optimizer_fc if epoch < 5 else optimizer_all
        
        # Iterate over data
        for inputs, labels in tqdm(train_loader, desc=f"Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Zero the parameter gradients
            current_optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            current_optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
        
        if model_type == "resnet":
            scheduler.step()
        
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        
        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        # No gradient calculation for validation
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Forward pass
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                # Statistics
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
        
        val_loss = val_loss / len(val_dataset)
        val_acc = val_corrects.double() / len(val_dataset)
        
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"=> Saved best model with accuracy: {best_acc:.4f}")
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            torch.save(model.state_dict(), model_save_path)
    
    print(f"Best val Acc: {best_acc:.4f}")
    
    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train classifier for floor plan analysis")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--output", type=str, default="weights/classifier.pth", help="Path to save model")
    parser.add_argument("--model", type=str, default="clip", choices=["clip", "resnet"], help="Model type")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    
    args = parser.parse_args()
    
    train_model(
        args.data,
        args.output,
        model_type=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main() 