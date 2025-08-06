"""
Dataset handling utilities for floor plan analysis
"""
import os
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


def load_coco_annotation(json_file):
    """
    Load COCO format annotations
    
    Args:
        json_file: Path to JSON file
        
    Returns:
        Loaded annotations
    """
    with open(json_file, "r") as f:
        return json.load(f)


def process_annotation(ann, categories, image_id_to_filename, image_folder, save_folder, jap_dict):
    """
    Process a single annotation and save the cropped image
    
    Args:
        ann: Annotation data
        categories: Category mapping
        image_id_to_filename: Mapping from image ID to filename
        image_folder: Folder containing images
        save_folder: Folder to save processed images
        jap_dict: Dictionary mapping English to Japanese room names
    """
    image_id = ann["image_id"]
    category_id = ann["category_id"]
    segmentation = ann["segmentation"]

    category_name = categories[category_id]

    if category_name not in jap_dict:
        return

    if image_id not in image_id_to_filename:
        return
    
    image_path = os.path.join(image_folder, image_id_to_filename[image_id])
    if not os.path.exists(image_path):
        return

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        return

    # Create mask from segmentation
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for seg in segmentation:
        points = np.array(seg, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [points], 255)

    # Get bounding box
    x, y, w, h = cv2.boundingRect(mask)

    # Crop image and mask
    cropped_image = image[y:y+h, x:x+w]
    cropped_mask = mask[y:y+h, x:x+w]

    # Create black background
    masked_cropped_image = np.zeros_like(cropped_image)
    
    # Apply mask to cropped image
    for c in range(3):
        masked_cropped_image[:, :, c] = cropped_image[:, :, c] * (cropped_mask // 255)
    
    category_folder = os.path.join(save_folder, category_name)
    os.makedirs(category_folder, exist_ok=True)

    save_filename = f"{image_id}_{ann['id']}.jpg"
    save_path = os.path.join(category_folder, save_filename)
    cv2.imwrite(save_path, masked_cropped_image)

    # Add Japanese text
    text = jap_dict[category_name]

    pil_image = Image.fromarray(masked_cropped_image)
    draw = ImageDraw.Draw(pil_image)

    font_path = "Arial-Unicode.ttf"
    font_size = max(10, min(w, h) // 5)

    font = ImageFont.truetype(font_path, font_size)

    # Get text size
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Limit text area within image
    x_min = w // 6
    x_max = 3 * w // 6 - text_width
    y_min = h // 4
    y_max = 3 * h // 4 - text_height

    # Ensure valid position
    x = max(x_min, min(x_max, x_min))
    y = max(y_min, min(y_max, y_min))

    # Draw text on PIL image
    draw.text((x, y), text, font=font, fill=(0, 0, 0))

    # Convert PIL image back to OpenCV
    image = np.array(pil_image)

    save_filename = f"{image_id}_{ann['id']}_jap.jpg"
    save_path = os.path.join(category_folder, save_filename)
    cv2.imwrite(save_path, image)


def extract_segmentations(json_path, image_folder, save_folder, jap_dict):
    """
    Extract segmentations from COCO format annotations
    
    Args:
        json_path: Path to JSON file
        image_folder: Folder containing images
        save_folder: Folder to save processed images
        jap_dict: Dictionary mapping English to Japanese room names
    """
    annotations = load_coco_annotation(json_path)
    
    # Mapping category_id -> category_name
    categories = {cat["id"]: cat["name"] for cat in annotations["categories"]}

    # Save image info by ID
    image_id_to_filename = {img["id"]: img["file_name"] for img in annotations["images"]}

    for ann in tqdm(annotations["annotations"]):
        process_annotation(ann, categories, image_id_to_filename, image_folder, save_folder, jap_dict)


def prepare_dataset(dataset_path, save_path, jap_dict):
    """
    Prepare dataset for training
    
    Args:
        dataset_path: Path to original dataset
        save_path: Path to save processed dataset
        jap_dict: Dictionary mapping English to Japanese room names
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Process train, val, test sets
    for split in ["train", "val", "test"]:
        json_path = os.path.join(dataset_path, f"{split}.json")
        image_folder = os.path.join(dataset_path, split)
        
        extract_segmentations(json_path, image_folder, save_path, jap_dict) 