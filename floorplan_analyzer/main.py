"""
Main script for floor plan analysis
"""
import os
import time
import cv2
import argparse
from floorplan_analyzer.models.segmentation import InstanceSegmentation


def process_images(input_dir, output_dir, yolo_weight, classifier_weight, use_ocr=True):
    """
    Process all images in a directory
    
    Args:
        input_dir: Input directory containing images
        output_dir: Output directory for processed images
        yolo_weight: Path to YOLO weights
        classifier_weight: Path to classifier weights
        use_ocr: Whether to use OCR
    """
    model = InstanceSegmentation(yolo_weight, classifier_weight)
    
    os.makedirs(output_dir, exist_ok=True)
    
    files = os.listdir(input_dir)
    files = sorted(files)
    
    print(f"Found {len(files)} images to process")
    
    for file in files:
        t1 = time.time()
        
        print(f"\nProcessing {file}")
        
        image_path = os.path.join(input_dir, file)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Could not read image {file}")
            continue
            
        processed_image = model.predict_floorplan(
            image, 
            yolo_conf_thresh=0.1, 
            fillwhite=False, 
            draw_textbox=True, 
            ocr=use_ocr
        )
        
        output_path = os.path.join(output_dir, file)
        cv2.imwrite(output_path, processed_image)
        
        print(f"Processing time: {time.time() - t1:.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description="Floor plan analysis")
    parser.add_argument("--input", type=str, required=True, help="Input directory containing images")
    parser.add_argument("--output", type=str, default="results", help="Output directory for processed images")
    parser.add_argument("--yolo", type=str, default="weights/last2_25_2_epoch20.pt", help="Path to YOLO weights")
    parser.add_argument("--classifier", type=str, default="weights/segment/clip.pth", help="Path to classifier weights")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR")
    
    args = parser.parse_args()
    
    process_images(
        args.input, 
        args.output, 
        args.yolo, 
        args.classifier, 
        use_ocr=not args.no_ocr
    )


if __name__ == "__main__":
    main() 