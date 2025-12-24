#Importing libraries
import argparse
import json
import os
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms, models


def data_preparing(data_dir, batch_size):
    """
    Prepares datasets and dataloaders for training, validation, and testing.
    
    Args:
    data_dir: str - root directory containing 'train', 'valid', 'test' subfolders
    batch_size: int - batch size for DataLoader
    
    Returns:
    image_datasets: dict - contains PyTorch ImageFolder datasets for 'train', 'valid', 'test'
    dataloaders: dict - contains DataLoader objects for 'train', 'valid', 'test'
    """
    train_dir = os.path.join(data_dir, 'flowers/train')
    valid_dir = os.path.join(data_dir, 'flowers/valid')
    test_dir = os.path.join(data_dir, 'flowers/test')
    
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomRotation(42),
            transforms.Resize((200, 200)),
            transforms.ColorJitter(brightness=1.22, contrast=0.5, saturation=0.25),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        'valid': transforms.Compose([
            transforms.Resize((200, 200)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((200, 200)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    }
    
    image_datasets = {
        'train': datasets.ImageFolder(train_dir, transform=data_transforms['train']),
        'valid': datasets.ImageFolder(valid_dir, transform=data_transforms['valid']),
        'test': datasets.ImageFolder(test_dir, transform=data_transforms['test'])
    }
    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, shuffle=True),
        'valid': DataLoader(image_datasets['valid'], batch_size=batch_size, shuffle=False),
        'test': DataLoader(image_datasets['test'], batch_size=batch_size, shuffle=False)
    }
    
    return image_datasets, dataloaders

architecture_dict = {
    # ResNets
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet101": (models.resnet101, models.ResNet101_Weights.DEFAULT),
    "resnet152": (models.resnet152, models.ResNet152_Weights.DEFAULT),

    # VGGs
    "vgg11": (models.vgg11, models.VGG11_Weights.DEFAULT),
    "vgg11_bn": (models.vgg11_bn, models.VGG11_BN_Weights.DEFAULT),
    "vgg13": (models.vgg13, models.VGG13_Weights.DEFAULT),
    "vgg13_bn": (models.vgg13_bn, models.VGG13_BN_Weights.DEFAULT),
    "vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT),
    "vgg16_bn": (models.vgg16_bn, models.VGG16_BN_Weights.DEFAULT),
    "vgg19": (models.vgg19, models.VGG19_Weights.DEFAULT),
    "vgg19_bn": (models.vgg19_bn, models.VGG19_BN_Weights.DEFAULT),

    # DenseNets
    "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
    "densenet161": (models.densenet161, models.DenseNet161_Weights.DEFAULT),
    "densenet169": (models.densenet169, models.DenseNet169_Weights.DEFAULT),
    "densenet201": (models.densenet201, models.DenseNet201_Weights.DEFAULT),

    # EfficientNets
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "efficientnet_b1": (models.efficientnet_b1, models.EfficientNet_B1_Weights.DEFAULT),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.DEFAULT),
    "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights.DEFAULT),
    "efficientnet_b4": (models.efficientnet_b4, models.EfficientNet_B4_Weights.DEFAULT),
    "efficientnet_b5": (models.efficientnet_b5, models.EfficientNet_B5_Weights.DEFAULT),
    "efficientnet_b6": (models.efficientnet_b6, models.EfficientNet_B6_Weights.DEFAULT),
    "efficientnet_b7": (models.efficientnet_b7, models.EfficientNet_B7_Weights.DEFAULT),

    # MobileNets
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),

    # AlexNet
    "alexnet": (models.alexnet, models.AlexNet_Weights.DEFAULT)
}


optimizer_dict = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD
}

def build_model(args, image_datasets):
    """
    Builds and prepares a model for training using specified architecture and hyperparameters.
    
    Args:
    args: Namespace - command line arguments containing architecture, hidden layers, learning rate, optimizer, dropout, gpu
    image_datasets: dict - dictionary of PyTorch ImageFolder datasets (for determining number of classes)
    
    Returns:
    model: nn.Module - PyTorch model ready for training
    criterion: nn.Module - loss function (CrossEntropyLoss)
    optimizer: torch.optim.Optimizer - optimizer for training
    device: torch.device - device where model is loaded (CPU or GPU)
    in_features: int - number of input features to the first classifier layer
    """
    
    model_constructor, model_weights = architecture_dict[args.arch]
    model = model_constructor(weights=model_weights)
    
    # Extracting arguments
    hidden_layers = [int(x) for x in args.hidden_layers.split(',')]
    dropout = args.dropout
        
    # Input size of the original classifier
    input_size = None

    if hasattr(model, 'classifier'):
        # Handles Sequential and non-Sequential classifiers
        for module in model.classifier.modules():
            if isinstance(module, nn.Linear):
                input_size = module.in_features
                break

    elif hasattr(model, 'fc'):
        # ResNet-style models
        input_size = model.fc.in_features

    if input_size is None:
        raise ValueError(f"Cannot determine classifier input size for model {args.arch}")
    
    in_features = input_size

    # Number of outputs
    num_classes = len(image_datasets['train'].classes)
    
    # Define a new feed-forward classifier
    layers = []
    for h in hidden_layers:
        layers.append(nn.Linear(input_size, h))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        input_size = h
        
    # Final output layer
    layers.append(nn.Linear(input_size, num_classes))
    
    if hasattr(model, 'classifier'):
        model.classifier = nn.Sequential(*layers)
    else:  # assume ResNet style
        model.fc = nn.Sequential(*layers)
    
    # Freeze feature layers
    if hasattr(model, 'features'):
        for param in model.features.parameters():
            param.requires_grad = False
    else:
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
    
    # Define a loss criterion
    criterion = nn.CrossEntropyLoss()
    
    # Checking GPU capability and preference
    device = torch.device("cuda" if (torch.cuda.is_available() and args.gpu) else "cpu")
    model = model.to(device)
    
    optimizer = optimizer_dict[args.optimizer](
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=1e-4
    )
    
    return model, criterion, optimizer, device, in_features

def training_sequence(model, dataloaders, criterion, optimizer, device, num_epochs):
    """
    Trains the model for a specified number of epochs with training and validation loops.
    
    Args:
    model: nn.Module - model to be trained
    dataloaders: dict - dictionary containing DataLoader objects for 'train', 'valid', 'test'
    criterion: nn.Module - loss function
    optimizer: torch.optim.Optimizer - optimizer
    device: torch.device - device for training (CPU or GPU)
    num_epochs: int - number of training epochs
    
    Returns:
    model: nn.Module - trained model
    """
    
    train_loader = dataloaders["train"]
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_corrects = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)
        
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = running_corrects.double() / len(train_loader.dataset)

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_train_loss:.4f}, "
              f"Acc: {epoch_train_acc:.4f}")
        
        validation_sequence(model, dataloaders, criterion, device)
    
    return model

def validation_sequence(model, dataloaders, criterion, device):
    """
    Evaluates the model on the validation set and prints loss and accuracy.
    
    Args:
    model: nn.Module - trained model
    dataloaders: dict - dictionary containing DataLoader objects for 'train', 'valid', 'test'
    criterion: nn.Module - loss function
    device: torch.device - device for evaluation (CPU or GPU)
    
    Returns:
    None
    """
    
    model.eval()
    valid_loader = dataloaders["valid"]
    valid_running_loss = 0.0
    valid_running_corrects = 0
    
    with torch.no_grad():
        for inputs, labels in valid_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            valid_running_loss += loss.item() * inputs.size(0)
            valid_running_corrects += torch.sum(preds == labels)
            
    valid_loss = valid_running_loss / len(valid_loader.dataset)
    valid_accuracy = valid_running_corrects.double() / len(valid_loader.dataset)
    print(f"Validation loss: {valid_loss:.4f}, Accuracy: {valid_accuracy:.4f}")