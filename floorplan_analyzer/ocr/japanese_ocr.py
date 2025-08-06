"""
Japanese OCR module for text recognition in floor plans
"""
import re
import jaconv
import torch
from PIL import Image
from transformers import AutoFeatureExtractor, AutoTokenizer, VisionEncoderDecoderModel


class JapaneseOCR:
    def __init__(self, model_path="model/") -> None:
        """
        Initialize Japanese OCR model
        
        Args:
            model_path: Path to model directory
        """
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        # Load model
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        self.model = model.to(self.dev)
        
    def post_process(self, text):
        """
        Post-process OCR text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Processed text
        """
        text = ''.join(text.split())
        text = text.replace('…', '...')
        text = re.sub('[・.]{2,}', lambda x: (x.end() - x.start()) * '.', text)
        text = jaconv.h2z(text, ascii=True, digit=True)
        return text

    def infer(self, image: Image.Image):
        """
        Perform OCR on an image
        
        Args:
            image: PIL Image
            
        Returns:
            Recognized text
        """
        image = image.convert('L').convert('RGB')
        pixel_values = self.feature_extractor(image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.dev)
        output = self.model.generate(pixel_values)[0]
        text = self.tokenizer.decode(output, skip_special_tokens=True)
        text = self.post_process(text)
        return text.strip().replace(" ", "")


def post_process_room_text(text):
    """
    Post-process room text based on Japanese room naming conventions
    
    Args:
        text: Raw room text
        
    Returns:
        Processed room text
    """
    if "階段" in text and "収納" in text:  # Stair + Storage -> Storage
        return "収納"
    if "洗面" in text and "収納" in text:  # Laundry + Storage -> Laundry
        return "洗面"
    if "洗面" in text and "脱衣" in text:  # Laundry + Changing -> Laundry
        return "洗面"
    if "LDK" in text or "ＬＤＫ" in text:  # Prioritize LDK
        return "LDK"
    if ("リビング" in text and "ダイニン" in text) or ("リビング" in text and "キッチ" in text) or ("キッチ" in text and "ダイニン" in text):
        return "LDK"
    if "和室" in text:  # Prioritize Japanese-styled room
        return "和室"
    if "洋室" in text:  # Prioritize Western-styled room
        return "洋室"
    if "寝室" in text:
        return "寝室"
    if "収納" in text and "吹抜" in text:
        return "収納"
    
    return text 