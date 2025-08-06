"""
Instance segmentation model for floor plan analysis
"""
import numpy as np
import cv2
import torch
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms
import json
from paddleocr import PaddleOCR

from floorplan_analyzer.models.vision_encoder import VisionEncoder
from floorplan_analyzer.ocr.japanese_ocr import JapaneseOCR, post_process_room_text
from floorplan_analyzer.utils.image_processing import (
    crop_mask, put_text, remove_overlap_contours, get_n_colors
)


class InstanceSegmentation:
    """
    Instance segmentation model for floor plan analysis
    """
    def __init__(self, yolo_path, classifier_path):
        """
        Initialize the instance segmentation model
        
        Args:
            yolo_path: Path to YOLO model
            classifier_path: Path to classifier model
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Segmentation
        self.detector = YOLO(model=yolo_path, task="segment")
        self.detector.fuse()

        # Classification
        self.class_names = [
            'Bathroom', 'Bedroom', 'Closet', 'Entrance', 'Hall', 
            'Japanese-styled room', 'Kitchen', 'LDK', 'Laundry room', 
            'Living room', 'Pantry', 'Stair', 'Storage', 'Toilet', 
            'Western-styled room'
        ]

        if "resnet" in classifier_path:
            from torchvision import models
            import torch.nn as nn
            self.classifier = models.resnet18(pretrained=False)
            num_ftrs = self.classifier.fc.in_features
            self.classifier.fc = nn.Linear(num_ftrs, len(self.class_names))
        else:
            import timm
            image_model = "edgenext_small"
            projection_layers = 3
            embed_dim = 512
            image_base = timm.create_model(image_model, num_classes=0)
            self.classifier = VisionEncoder(
                image_base, 
                image_base.num_features, 
                embed_dim, 
                projection_layers, 
                self.class_names
            )

        self.classifier.load_state_dict(torch.load(classifier_path, map_location=self.device))
        self.classifier.to(self.device)
        self.classifier.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Japanese OCR
        self.text_detector = PaddleOCR(use_angle_cls=True, lang='japan')
        self.japOCR = JapaneseOCR()

        # Load Japanese dictionary
        try:
            with open("jap_dict.json", "r") as file:
                self.jap_dict = json.load(file)
        except FileNotFoundError:
            self.jap_dict = {
                "Laundry Room": "洗面脱衣室",
                "Bathroom": "浴室",
                "Washroom": "洗面室",
                "Living Room": "リビング",
                "Kitchen": "キッチン",
                "Entrance": "玄関",
                "Walk-in Closet": "クローゼット",
                "Toilet": "トイレ",
                "Balcony": "バルコニー",
                "Japanese-styled room": "和室",
                "Western-styled room": "注室",
                "Bedroom": "寝室",
                "Garage": "ガレージ",
                "Storage Room": "収納",
                "Dining Area": "キッチン"
            }

    def __call__(self, image):
        """
        Process an image
        
        Args:
            image: Input image
            
        Returns:
            Detection results
        """
        return self.model_predict(image)

    def model_predict(self, image):
        """
        Predict using YOLO model
        
        Args:
            image: Input image
            
        Returns:
            Detection results
        """
        results = []
        if image is not None:
            results = self.detector.predict(image, verbose=False, conf=0.1, iou=0.3)

        return results

    def predict_room(self, image, threshold=0.3):
        """
        Predict room type using classifier
        
        Args:
            image: Input image
            threshold: Confidence threshold
            
        Returns:
            Predicted room type
        """
        image = Image.fromarray(image)
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.classifier(image)
            probs = torch.nn.functional.softmax(output, dim=1)
            max_prob, predicted = torch.max(probs, 1)

        max_prob = max_prob.item()

        return self.class_names[predicted.item()]
    
    def predict_room_OCR(self, origin_image, image, threshold=0.3, contour=None):
        """
        Predict room type using OCR and classifier
        
        Args:
            origin_image: Original image
            image: Cropped image
            threshold: Confidence threshold
            contour: Room contour
            
        Returns:
            Predicted room type, color, and text boxes
        """
        def polygon_to_bbox(polygon):
            x_coords = [point[0] for point in polygon]
            y_coords = [point[1] for point in polygon]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            return (int(x_min), int(y_min), int(x_max), int(y_max))
        
        prediction = ""

        # PaddleOCR
        result = self.text_detector.ocr(image, cls=False)

        boxes = []
        if result[0] is not None:
            for line in result[0]:
                boxes.append(line[0])

            boxes = [polygon_to_bbox(box) for box in boxes]

            text = ""
            color = (255, 0, 0)
            for box in boxes:
                x1, y1, x2, y2 = box
                text_image = image[y1:y2, x1:x2]

                # OCR
                text += self.japOCR.infer(Image.fromarray(text_image[:,:,::-1]))
            
            text = post_process_room_text(text)
            print(text)

            for key, val in self.jap_dict.items():
                if key in text:
                    prediction = val
                    break
            
        if len(prediction) == 0:
            prediction = self.predict_room(image, threshold)
            color = (0, 0, 0)

        return prediction, color, boxes

    def predict_floorplan(self, image, yolo_conf_thresh=0.3, resnet_conf_thresh=0.3, fillwhite=False, draw_textbox=False, ocr=True):
        """
        Process a floor plan image
        
        Args:
            image: Input image
            yolo_conf_thresh: YOLO confidence threshold
            resnet_conf_thresh: Classifier confidence threshold
            fillwhite: Whether to fill with white
            draw_textbox: Whether to draw text boxes
            ocr: Whether to use OCR
            
        Returns:
            Processed image with annotations
        """
        results = self.model_predict(image)

        org_image = image.copy()
    
        cnts = results[0].masks

        filtered_cnts = remove_overlap_contours(cnts, image.shape, threshold=0.7)

        boxes = results[0].boxes
        fill_colors = get_n_colors(len(cnts))

        count = 0
        for (box, cnt, fill_color) in zip(boxes, filtered_cnts, fill_colors):
            conf = box.conf.cpu().numpy()[0]

            if conf < yolo_conf_thresh:
                continue

            masked_cropped_image, (xmin, ymin) = crop_mask(org_image, cnt)

            text_boxes = []
            color = (0, 0, 0)
            
            if ocr:
                predicted_room, color, text_boxes = self.predict_room_OCR(
                    image, masked_cropped_image, threshold=resnet_conf_thresh, contour=cnt
                )
            else:
                predicted_room = self.predict_room(masked_cropped_image, threshold=resnet_conf_thresh)

            if fillwhite:
                fill_color = (255, 255, 255)

            image = cv2.fillPoly(image, [cnt], fill_color)
            image = cv2.polylines(image, [cnt], True, (0, 0, 0), 1)

            if draw_textbox and len(text_boxes) != 0:
                for box in text_boxes:
                    image = cv2.rectangle(
                        image, 
                        (xmin + box[0], ymin + box[1]), 
                        (xmin + box[2], ymin + box[3]), 
                        (0, 0, 255), 
                        2
                    )
            
            image = put_text(image, cnt, predicted_room, color)
            count += 1

        return image 