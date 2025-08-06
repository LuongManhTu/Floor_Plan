"""
Script to prepare the dataset for floor plan analysis
"""
import os
import argparse
from floorplan_analyzer.data.dataset import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for floor plan analysis")
    parser.add_argument("--input", type=str, required=True, help="Input directory containing COCO dataset")
    parser.add_argument("--output", type=str, required=True, help="Output directory for processed dataset")
    parser.add_argument("--dict", type=str, default="jap_dict.json", help="Path to Japanese dictionary")
    
    args = parser.parse_args()
    
    # Japanese dictionary mapping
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
    
    # If dictionary file exists, load it
    if os.path.exists(args.dict):
        import json
        with open(args.dict, "r") as f:
            jap_dict = json.load(f)
    
    prepare_dataset(args.input, args.output, jap_dict)


if __name__ == "__main__":
    main() 