#Importing libraries
import json
import os
import time
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torch import nn, optim

from torchvision import transforms, models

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


def load_image(image_path):
    """
    Loading and processing image.
    Args:
    image_path: str - full path to image file
    
    Returns:
    image: tensor - returns image processed with process_image
    """
    image = Image.open(image_path)
    return process_image(image)

def process_image(image):
    """
    Makes transformation of the image.
    Args:
    image: PIL.Image - input image to be processed
    
    Returns:
    image_tensor: tensor - normalized image tensor ready for model input
    """
    
    # TODO: Process a PIL image for use in a PyTorch model
    preprocess = transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    image_tensor = preprocess(image)
    #image_np = image_tensor.permute(1,2,0).numpy()
        
    return image_tensor

def load_checkpoint(filepath, device):
    """
    Loads a trained model checkpoint and rebuilds the model.
    Args:
    filepath: str - path to the saved checkpoint file
    device: torch.device - device to load the model onto (cpu or cuda)
    
    Returns:
    model: torch.nn.Module - reconstructed model with loaded weights
    checkpoint: dict - checkpoint dictionary containing training metadata
    """
    # Load checkpoint dictionary
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    # Rebuild the model architecture
    model_constructor, _ = architecture_dict[checkpoint["arch"]]
    model = model_constructor()
    

    # Rebuild classifier from checkpoint
    in_features = checkpoint['classifier_input_features']
    hidden_layers = checkpoint['classifier_hidden_layers']
    if isinstance(hidden_layers, str):
        hidden_layers = [int(x) for x in hidden_layers.split(',')]
    dropout = checkpoint['dropout_probs']
    '''
    if isinstance(dropout, float):
        dropout = [dropout] * len(hidden_layers)
    '''
    num_classes = len(checkpoint['class_to_idx'])

    layers = []
    for h in hidden_layers:
        layers.append(nn.Linear(in_features, h))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        in_features = h

    layers.append(nn.Linear(in_features, num_classes))
    classifier_seq = nn.Sequential(*layers)
    
    if hasattr(model, 'classifier'):
        model.classifier = classifier_seq
    elif hasattr(model, 'fc'):
        model.fc = classifier_seq
    else:
        raise ValueError(f"Unsupported model architecture: {checkpoint['arch']}")
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])

    # Attach class mapping
    model.class_to_idx = checkpoint['class_to_idx']
    
    # Set model to evaluation mode
    model.to(device)
    model.eval()

    return model, checkpoint

def make_prediction(image_path, image_tensor, model, num_top_categories):
    """
    Predict the class (or classes) of an image using a trained deep learning model.
    Args:
    image_path: str - path to original image
    image_tensor: tensor - preprocessed tensor image, output of process_image
    num_top_categories: int - number of top categories to return
    
    Returns:
    top_k: tensor - tensor containing top probabilities
    top_class: tensor - tensor of indices of top classes
    label: str - label from image filename
    """
    
    model.eval()
    device = next(model.parameters()).device
    
    image = image_tensor.unsqueeze(0)
    image = image.to(device)
    label = os.path.splitext(os.path.basename(image_path))[0]
    
    with torch.no_grad():
        output = model(image)
        
    probs = torch.softmax(output, dim = 1)
    top_k, top_class = probs.topk(num_top_categories, dim = 1)
    
    return top_k, top_class, label

def present_results(top_k, top_class, label, image_tensor, num_top_categories):
    """
    Presenting results of prediction with image display.
    
    Args:
        top_k: list[float] - probabilities of top categories
        top_class: list[str] - names of top categories
        label: str - correct category name
        image_tensor: torch.Tensor - image tensor (C, H, W)
        num_top_categories: int - number of top results to show
    """
    
    print("Results of prediction:")
    for index in range(0,num_top_categories):
        print(f"{top_class[index]}: {top_k[index]:.4f}")
    show_image(image_tensor, label)

def show_image(image_tensor, title=None):
    """
    Display a PyTorch tensor as an image with an optional title.
    
    Args:
        image_tensor: torch.Tensor - image tensor (C, H, W)
        title: str - optional title to display
    """
    # If image is on GPU, move to CPU
    if image_tensor.is_cuda:
        image_tensor = image_tensor.cpu()
    
    # Convert tensor to numpy and transpose channels
    image = image_tensor.numpy().transpose((1, 2, 0))
    
    # Undo normalization if applied (common for torchvision models)
    # Assuming normalization was mean=[0.485, 0.456, 0.406] std=[0.229, 0.224, 0.225]
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    image = std * image + mean
    image = image.clip(0, 1)
    
    plt.imshow(image)
    plt.axis('off')
    
    if title is not None:
        plt.title(title)
    
    plt.show()
    
    