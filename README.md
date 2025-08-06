# FloorPlan Analyzer

A tool for analyzing and segmenting floor plan images with room type classification and Japanese text recognition.

## Features

- Floor plan room segmentation using YOLO
- Room type classification using ResNet or CLIP-based models
- Japanese text recognition for room labels
- Support for dataset preparation and model training

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/floorplan-analyzer.git
cd floorplan-analyzer
```

2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Download the pre-trained weights:

- YOLO segmentation model: `weights/last2_25_2_epoch20.pt`
- Room classification model: `weights/segment/clip.pth`

## Project Structure

```
floorplan_analyzer/
├── models/             # Model definitions
│   ├── vision_encoder.py
│   └── segmentation.py
├── ocr/                # OCR modules
│   ├── japanese_ocr.py
│   └── text_similarity.py
├── utils/              # Utility functions
│   └── image_processing.py
├── data/               # Dataset handling
│   ├── dataset.py
│   └── prepare_dataset.py
├── main.py             # Main script for inference
└── train.py            # Training script
```

## Usage

### Process Floor Plan Images

```bash
python -m floorplan_analyzer.main --input test_imgs --output results --yolo weights/last2_25_2_epoch20.pt --classifier weights/segment/clip.pth
```

Options:
- `--input`: Directory containing input images
- `--output`: Directory to save output images
- `--yolo`: Path to YOLO weights
- `--classifier`: Path to classifier weights
- `--no-ocr`: Disable OCR (use only classification)

### Prepare Dataset

```bash
python -m floorplan_analyzer.data.prepare_dataset --input data/roboflow_multiclass3301 --output data/classification/classification_text_full
```

Options:
- `--input`: Directory containing COCO dataset
- `--output`: Directory to save processed dataset
- `--dict`: Path to Japanese dictionary (default: jap_dict.json)

### Train Classifier

```bash
python -m floorplan_analyzer.train --data data/classification/classification_text_full --output weights/classifier.pth --model clip --epochs 30
```

Options:
- `--data`: Path to dataset directory
- `--output`: Path to save model
- `--model`: Model type (clip or resnet)
- `--epochs`: Number of training epochs
- `--batch-size`: Batch size

## Dependencies

- PyTorch
- OpenCV
- Ultralytics YOLO
- PaddleOCR
- Transformers
- timm

## License

MIT 