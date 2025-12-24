#Importing libraries
import argparse
import json
import os
import time

import torch
from torch import nn, optim
from torchvision import datasets, transforms, models

from predict_functions import load_image, process_image, load_checkpoint, make_prediction, present_results


def get_input_args():
    """
    Parses command line arguments for image prediction.
    
    Returns:
    args: Namespace - parsed command line arguments including:
        - input: str - path to input image
        - checkpoint: str - path to model checkpoint
        - gpu: bool - whether to use GPU if available
        - num_top_categories: int - number of top predictions to return
        - category_names: str - path to JSON file mapping class indices to names
    """
    
    parser = argparse.ArgumentParser()
    
    # Defining arguments
    parser.add_argument('input', type=str, help='Image to be used for testing')
    parser.add_argument('checkpoint', type=str)
    
    parser.add_argument('--gpu', action='store_true', help='Use GPU if available')
    parser.add_argument('--num_top_categories', type=int, default=3, help='Defines number of top results to be returned')
    parser.add_argument('--category_names', type=str, default='cat_to_name.json', help='json file that contains category name translation')
    
    return parser.parse_args()


def main():
    """
    Main function for running image prediction:
    - Parses command line arguments
    - Loads the model checkpoint
    - Loads and preprocesses the input image
    - Makes predictions with the model
    - Maps class indices to human-readable labels
    - Presents the top predictions
    
    Returns:
    None
    """
    args = get_input_args()
    
    #Set device
    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu == True else "cpu")
    
    #Loading model and checkpoint
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    
    #Load and preprocess image
    preprocessed_image = load_image(args.input)
    
    #Make prediction
    top_k, top_class, label = make_prediction(args.input, preprocessed_image, model, args.num_top_categories)
    
    #Load category names
    with open(args.category_names, 'r') as f:
        cat_to_name = json.load(f)
        
    #Map class indices to names
    top_class_names = [cat_to_name[str(idx)] for idx in top_class[0].tolist()]
    
    #Convert probablities to list
    top_k_list = top_k[0].tolist()
    
    present_results(top_k_list, top_class_names, label, preprocessed_image, args.num_top_categories)
    
if __name__ == "__main__":
    main()