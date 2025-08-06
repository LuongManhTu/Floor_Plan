from typing import Any
import numpy as np
import cv2
import torch
import os
import time
from PIL import Image
from ultralytics import YOLO
import imutils
import distinctipy
import random
from torchvision import datasets, transforms, models
import torch.nn as nn
import torch.nn.functional as F
import timm
import copy
import re
import jaconv
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from transformers import AutoFeatureExtractor, AutoTokenizer, VisionEncoderDecoderModel
import json
from paddleocr import PaddleOCR
import Levenshtein
import pykakasi

def phonetic_similarity(word1, word2):
    kakasi = pykakasi.kakasi()
    kakasi.setMode("H", "a")  # Hiragana -> Alphabet
    kakasi.setMode("K", "a")  # Katakana -> Alphabet
    kakasi.setMode("J", "a")  # Kanji -> Alphabet
    kakasi.setMode("r", "Hepburn")  # Chuyển sang hệ thống Hepburn
    conv = kakasi.getConverter()

    romaji1 = conv.do(word1)
    romaji2 = conv.do(word2)

    return 1 - (Levenshtein.distance(romaji1, romaji2) / max(len(romaji1), len(romaji2)))

def hybrid_distance(word1, word2):
    """
    Tính toán độ giống nhau bằng cách kết hợp Levenshtein và phonetic similarity.
    Trọng số có thể điều chỉnh theo nhu cầu.
    """
    lev_dist = Levenshtein.distance(word1, word2)
    phonetic_sim = phonetic_similarity(word1, word2)

    # Kết hợp hai phương pháp, có thể điều chỉnh trọng số
    score = lev_dist * 0.6 + (1 - phonetic_sim) * 0.4
    return score

def find_closest_word(input_word, word_list):
    closest_word = min(word_list, key=lambda w: hybrid_distance(input_word, w))
    return closest_word


IMAGE_MODEL = "edgenext_small"
PROJECTION_LAYERS = 3
EMBED_DIM = 512
image_base = timm.create_model(IMAGE_MODEL, num_classes=0)

class Projection(nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float=0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_in, d_out, bias=False)
        self.linear2 = nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed1 = self.linear1(x)
        embed2 = self.drop(self.linear2(F.gelu(embed1)))
        embeds = self.layer_norm(embed1 + embed2)
        return embeds

def projection_layers(d_in: int, d_out: int, layers: int) -> nn.Module:
    layers = sum(
        [[Projection(d_in, d_in), nn.GELU()] for _ in range(layers-1)], []
    ) + \
    [Projection(d_in, d_out)]
    return nn.Sequential(*layers)

class VisionEncoder(nn.Module):
    def __init__(self, base: nn.Module, d_in: int, d_out: int, n_projection_layers: int, class_names):
        super().__init__()
        self.base = base
        self.projection = projection_layers(d_in, d_out, n_projection_layers)
        
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad = False

        self.fc = nn.Linear(d_out, len(class_names))

    def forward(self, x):
        projected_vec = self.projection(self.base(x))
        return self.fc(projected_vec)


class JapaneseOCR:
    def __init__(self, model_path = "model/") -> None:
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        #load model
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        self.model = model.to(self.dev)
        
    def post_process(self, text):
        text = ''.join(text.split())
        text = text.replace('…', '...')
        text = re.sub('[・.]{2,}', lambda x: (x.end() - x.start()) * '.', text)
        text = jaconv.h2z(text, ascii=True, digit=True)
        return text

    def infer(self, image: Image.Image):
        image = image.convert('L').convert('RGB')
        pixel_values = self.feature_extractor(image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.dev)
        ouput = self.model.generate(pixel_values)[0]
        text = self.tokenizer.decode(ouput, skip_special_tokens=True)
        text = self.post_process(text)
        return text.strip().replace(" ", "")



def post_process(text):
    if "階段" in text and "収納" in text: # Stair + Storage -> Storage
        return "収納"
    if "洗面" in text and "収納" in text: # Laundry + Storage -> Laundry
        return "洗面"
    if "洗面" in text and "脱衣" in text: # Laundry + Changing -> Laundry
        return "洗面"
    if "LDK" in text or "ＬＤＫ" in text: # Prioritize LDK
        return "LDK"
    if ("リビング" in text and "ダイニン" in text) or ("リビング" in text and "キッチ" in text) or ("キッチ" in text and "ダイニン" in text):
        return "LDK"
    if "和室" in text: # Prioritize Japanese-styled room
        return "和室"
    if "洋室" in text: # Prioritize Western-styled room
        return "洋室"
    if "寝室" in text:
        return "寝室"
    if "収納" in text and "吹抜" in text:
        return "収納"
    

    return text


class InstanceSegmentation():
    def __init__(self, yolo_path, classifier_path) -> None:
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Segmentation
        self.detector = YOLO(model=yolo_path, task="segment")
        self.detector.fuse()

        # Classification
        # self.class_names = ['Bathroom', 'Bedroom', 'Closet', 'Dining room', 'Entrance', 'Garage', 'Kitchen', 'Laundry room', 'Living room', 'Storage', 'Toilet']
        self.class_names = ['Bathroom', 'Bedroom', 'Closet', 'Entrance', 'Hall', 'Japanese-styled room', 'Kitchen', 'LDK', 'Laundry room', 'Living room', 'Pantry', 'Stair', 'Storage', 'Toilet', 'Western-styled room']

        if "resnet" in classifier_path:
            self.classifier = models.resnet18(pretrained=False)
            num_ftrs = self.classifier.fc.in_features
            self.classifier.fc = nn.Linear(num_ftrs, len(self.class_names))
        else:
            base_model = models.resnet18(pretrained=False)
            base_model.fc = nn.Identity()
            self.classifier = VisionEncoder(base_model, d_in=512, d_out=256, n_projection_layers=2)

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

        with open("jap_dict.json", "r") as file:
            self.jap_dict = json.load(file)

    def __call__(self, image):
        return self.model_predict(image)

    @staticmethod
    def get_n_colors(n: int, pastel_factor=0.7):
        _colors = distinctipy.get_colors(n, pastel_factor=pastel_factor)
        colors = [(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)) for c in _colors]
        return colors

    def model_predict(self, image):
        results = []
        if image is not None:
            results = self.detector.predict(image, verbose=False, conf=0.1, iou=0.3)

        return results

    def predict_room(self, image, threshold=0.3):
        image = Image.fromarray(image)
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.classifier(image)
            probs = torch.nn.functional.softmax(output, dim=1)
            max_prob, predicted = torch.max(probs, 1)

        max_prob = max_prob.item()

        return self.class_names[predicted.item()]
    
    def predict_room_OCR(self, origin_image, image, threshold=0.3, contour=None):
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
            
            text = jaconv.z2h(text, kana=False, digit=True, ascii=True)

            text = post_process(text)
            print(text)

            for key, val in self.jap_dict.items():
                if key in text:
                    prediction = val
                    break

            # if len(prediction) == 0:
            #     list_words = self.jap_dict.keys()
            #     prediction = self.jap_dict[find_closest_word(text, list_words)]
            #     color = (255, 255, 0)
            
        if len(prediction) == 0:
            prediction = self.predict_room(image, threshold)
            color = (0, 0, 0)

        return prediction, color, boxes
    
    def predict_room_OCR_paddle(self, origin_image, image, threshold=0.3, contour=None):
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
            text = ""
            color = (255, 0, 0)

            for line in result[0]:
                text += str(line[1][0])
                boxes.append(line[0])

            text = post_process(text)

            print(text)
            boxes = [polygon_to_bbox(box) for box in boxes]

            for key, val in self.jap_dict.items():
                if key in text:
                    prediction = val
                    break
                        
            # if len(prediction) == 0:
            #     list_words = self.jap_dict.keys()
            #     prediction = self.jap_dict[find_closest_word(text, list_words)]
            #     color = (0, 255, 255)
            
        if len(prediction) == 0:
            prediction = self.predict_room(image, threshold)
            color = (0, 0, 0)

        return prediction, color, boxes

    def crop_mask(self, image, cnt):
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [cnt], 255)

        x, y, w, h = cv2.boundingRect(mask)

        cropped_image = image[y:y+h, x:x+w]
        cropped_mask = mask[y:y+h, x:x+w]

        masked_cropped_image = np.zeros_like(cropped_image)
        
        for c in range(3):
                masked_cropped_image[:, :, c] = cropped_image[:, :, c] * (cropped_mask // 255)

        return masked_cropped_image, (x, y)
    
    def putText(self, image, cnt, text, color):
        M = cv2.moments(cnt)
        if M['m00'] != 0:
            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])
        else:
            cX, cY = 10, 10

        font = cv2.FONT_HERSHEY_SIMPLEX
        
        font_scale = 0.5
        font_color = color
        font_thickness = 1
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]

        text_x = cX - text_size[0] // 3
        text_y = cY + text_size[1] // 3
        image = self.putJapaneseText(image, text, font_color, text_x, text_y)

        return image

    def putJapaneseText(self, image: cv2.Mat, text: str, color: tuple, text_x: int, text_y: int):
        image_pil = Image.fromarray(image)
        draw = ImageDraw.Draw(image_pil)
        font_path = "Arial-Unicode.ttf"
        font = ImageFont.truetype(font_path, size=15)
        draw.text((text_x, text_y), text, font=font, fill=color)
        image = np.array(image_pil)
        return image

    def remove_overlap_contours(self, cnts, image_shape, threshold=0.9):
        def compute_iou(mask1, mask2):
            intersection = np.logical_and(mask1, mask2).sum()
            area1 = mask1.sum()
            area2 = mask2.sum()

            if area1 == 0 or area2 == 0:
                return 0

            return max(intersection / area1, intersection / area2)

        num_masks = len(cnts)
        masks = []
        new_cnts = []

        for cnt in cnts:
            cnt = cnt[0].xy[0].astype(int)
            mask = np.zeros(image_shape[:2], dtype=np.uint8)
            cv2.drawContours(mask, [cnt.astype(np.int32)], -1, 1, thickness=cv2.FILLED)
            masks.append(mask)
            new_cnts.append(cnt)

        keep = set(range(num_masks))

        for i in range(num_masks):
            for j in range(i + 1, num_masks):
                iou = compute_iou(masks[i], masks[j])
                if iou > threshold:
                    if cv2.contourArea(new_cnts[i]) > cv2.contourArea(new_cnts[j]):
                        keep.discard(j)
                    else:
                        keep.discard(i)

        return [new_cnts[i] for i in keep]
    

    def predict_floorplan(self, image, yolo_conf_thresh=0.3, resnet_conf_thresh=0.3, fillwhite=False, draw_textbox=False, ocr=True):
        results = self.model_predict(image)

        org_image = copy.deepcopy(image)
    
        cnts = results[0].masks

        filtered_cnts = self.remove_overlap_contours(cnts, image.shape, threshold=0.7)

        boxes = results[0].boxes
        fill_colors = self.get_n_colors(len(cnts))

        count = 0
        for (box, cnt, fill_color) in zip(boxes, filtered_cnts, fill_colors):
            conf = box.conf.cpu().numpy()[0]

            if conf < yolo_conf_thresh:
                continue

            masked_cropped_image, (xmin, ymin) = self.crop_mask(org_image, cnt)

            cv2.imwrite(f"test_crop/{count}.jpg", masked_cropped_image) 

            text_boxes = []
            color = (0, 0, 0)
            
            if ocr:
                predicted_room, color, text_boxes = self.predict_room_OCR(image, masked_cropped_image, threshold=resnet_conf_thresh, contour=cnt)
            else:
                predicted_room = self.predict_room(masked_cropped_image, threshold=resnet_conf_thresh)

            if fillwhite:
                fill_color = (255, 255, 255)

            image = cv2.fillPoly(image, [cnt], fill_color)
            image = cv2.polylines(image, [cnt], True, (0, 0, 0), 1)

            if draw_textbox and len(text_boxes) != 0:
                for box in text_boxes:
                    image = cv2.rectangle(image, (xmin + box[0], ymin + box[1]), (xmin + box[2], ymin + box[3]), (0,0,255), 2)
            
            image = self.putText(image, cnt, predicted_room, color)
            count += 1

        return image




if __name__ == '__main__':

    yolo_weight = 'weights/last2_25_2_epoch20.pt'
    classifier_weight ='weights/resnet_27_2_epoch5.pth'

    model = InstanceSegmentation(yolo_weight, classifier_weight)

    img_dir = "test_imgs_2"

    os.makedirs("test_results", exist_ok=True)

    files = os.listdir(img_dir)
    files = sorted(files)

    print("Num images: ", len(files))

    for file in files:
        # if "間どり2530坪3LDK東玄関転回2階" not in file:
        #     continue

        t1 = time.time()

        print()
        print(file)

        image = cv2.imread(os.path.join(img_dir, file))
        origin_image_load = cv2.imread(os.path.join(img_dir, file))
        image = model.predict_floorplan(image, yolo_conf_thresh=0.1, fillwhite=False, draw_textbox=True, ocr=True)
        cv2.imwrite(os.path.join('./test_results', file), image)

        print(time.time() - t1)