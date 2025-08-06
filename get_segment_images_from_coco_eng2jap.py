import os
import json
import cv2
import numpy as np
from pycocotools import mask as maskUtils
from tqdm import tqdm
import random
from PIL import Image, ImageDraw, ImageFont

# import craft functions
from craft_text_detector import (
      read_image,
      load_craftnet_model,
      load_refinenet_model,
      get_prediction,
      export_detected_regions,
      export_extra_results,
      empty_cuda_cache
)

refine_net = load_refinenet_model(cuda=True)
craft_net = load_craftnet_model(cuda=True)

def remove_text(image):
      image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

      res = get_prediction(
            image=image,
            craft_net=craft_net,
            refine_net=refine_net,
            text_threshold=0.9,
            link_threshold=0.9,
            low_text=0.4,
            cuda=True,
            long_size=1280
      )

      for cnt in res['polys']:
            cnt = np.array(cnt, dtype=np.int32)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.polylines(mask, [cnt], isClosed=True, color=255, thickness=2)
            cv2.fillPoly(mask, [cnt], color=0)  # Loại bỏ vùng bên trong polygon

            indices = np.where(mask == 255)
            surrounding_pixels = image[indices]

            if len(surrounding_pixels) > 0:
                  mean_color = tuple(np.mean(surrounding_pixels, axis=0).astype(int))
            else:
                  mean_color = (255, 255, 255)  # Giá trị mặc định nếu không có điểm nào

            cv2.fillPoly(image, [cnt], color=tuple(map(int, mean_color)))

      return image


jap_dict = {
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

# Thư mục dữ liệu gốc và thư mục lưu dữ liệu classification
DATASET_PATH = "data/roboflow_multiclass3301"
SAVE_PATH = "data/classification/classification_text_full"

os.makedirs(SAVE_PATH, exist_ok=True)

def load_coco_annotation(json_file):
      with open(json_file, "r") as f:
            return json.load(f)
      
def process_ann(ann, categories, image_id_to_filename):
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

      # Đọc ảnh
      image = cv2.imread(image_path)
      if image is None:
            return

      # Tạo mask từ segmentation
      mask = np.zeros(image.shape[:2], dtype=np.uint8)
      for seg in segmentation:
            points = np.array(seg, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [points], 255)

      # Lấy bounding box của đối tượng
      x, y, w, h = cv2.boundingRect(mask)

      # Cắt ảnh và mask theo bounding box
      cropped_image = image[y:y+h, x:x+w]
      cropped_mask = mask[y:y+h, x:x+w]

      # Tạo nền đen
      masked_cropped_image = np.zeros_like(cropped_image)
      
      # Áp dụng mask lên ảnh crop
      for c in range(3):  # Lặp qua từng kênh màu (BGR)
            masked_cropped_image[:, :, c] = cropped_image[:, :, c] * (cropped_mask // 255)

      # Remove original text
      try:
            masked_cropped_image = remove_text(masked_cropped_image)
      except:
            masked_cropped_image = masked_cropped_image
      
      category_folder = os.path.join(SAVE_PATH, category_name)
      os.makedirs(category_folder, exist_ok=True)

      save_filename = f"{image_id}_{ann['id']}.jpg"
      save_path = os.path.join(category_folder, save_filename)
      cv2.imwrite(save_path, masked_cropped_image)

      # Add jap text
      text = jap_dict[category_name]

      pil_image = Image.fromarray(masked_cropped_image)
      draw = ImageDraw.Draw(pil_image)

      font_path = "Arial-Unicode.ttf"
      font_size = max(10, min(w, h) // 5)

      font = ImageFont.truetype(font_path, font_size)

      # Lấy kích thước chữ
      bbox = draw.textbbox((0, 0), text, font=font)
      text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]

      # Giới hạn vùng chữ nằm trong ảnh
      x_min = w // 6
      x_max = 3 * w // 6 - text_width
      y_min = h // 4
      y_max = 3 * h // 4 - text_height

      # Đảm bảo vị trí hợp lệ
      x = random.randint(x_min, max(x_min, x_max))
      y = random.randint(y_min, max(y_min, y_max))

      # Vẽ chữ lên ảnh PIL
      draw.text((x, y), text, font=font, fill=(0, 0, 0))

      # Chuyển ảnh PIL về OpenCV
      image = np.array(pil_image)

      save_filename = f"{image_id}_{ann['id']}_jap.jpg"
      save_path = os.path.join(category_folder, save_filename)
      cv2.imwrite(save_path, image)

def extract_segmentations(json_path, image_folder):
      annotations = load_coco_annotation(json_path)
      
      # Mapping category_id -> category_name
      categories = {cat["id"]: cat["name"] for cat in annotations["categories"]}

      # Lưu thông tin ảnh theo ID
      image_id_to_filename = {img["id"]: img["file_name"] for img in annotations["images"]}

      for ann in tqdm(annotations["annotations"]):
            process_ann(ann, categories, image_id_to_filename)


# Chạy hàm cho từng bộ train, val, test
for split in ["train", "val", "test"]:
      json_path = os.path.join(DATASET_PATH, f"{split}.json")
      image_folder = os.path.join(DATASET_PATH, split)
      
      extract_segmentations(json_path, image_folder)