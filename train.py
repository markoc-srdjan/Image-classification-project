# Importing libraries
import argparse
import json
import os
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from train_functions import data_preparing, build_model, training_sequence

def get_input_args():
    """
    Parses command line arguments for training the model.
    
    Returns:
    args: Namespace - parsed command line arguments including data directory, architecture,
           epochs, learning rate, hidden layers, dropout, optimizer, batch size, GPU flag,
           and checkpoint save directory.
    """
    
    parser = argparse.ArgumentParser()
    
    # Defining arguments
    parser.add_argument('--save_dir', type=str, default='.', help='Location for saving the checkpoint')
    parser.add_argument('--arch', default='efficientnet_b5')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--hidden_layers', type=str, default='512,256')
    parser.add_argument('--gpu', action='store_true', help='Use GPU if available')
    parser.add_argument('--dropout', type=float, default=0.33)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('data_dir', type=str)
    
    return parser.parse_args()

def main():
    """
    Main function for training the model:
    - Parses command line arguments
    - Prepares datasets and dataloaders
    - Builds and initializes the model
    - Runs the training sequence
    - Saves the trained model checkpoint
    
    Returns:
    None
    """
        
    args = get_input_args()
    
    image_datasets, dataloaders = data_preparing(args.data_dir, args.batch_size)
    
    model, criterion, optimizer, device, in_features = build_model(args, image_datasets)
    
    model = training_sequence(model, dataloaders, criterion, optimizer, device, args.epochs) 

    model.class_to_idx = image_datasets['train'].class_to_idx
    checkpoint = {
        'arch': args.arch,
        'optimizer_type': args.optimizer,
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_to_idx': model.class_to_idx,
        'classifier_input_features': in_features,
        'classifier_hidden_layers': args.hidden_layers,
        'dropout_probs': args.dropout,
        'criterion': criterion,
        'learning_rate': args.learning_rate,
    }
    save_path = os.path.join(args.save_dir, 'checkpoint.pth')

    torch.save(checkpoint, save_path)
    
if __name__ == "__main__":
    main()