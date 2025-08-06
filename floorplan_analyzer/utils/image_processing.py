"""
Image processing utilities for floor plan analysis
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def crop_mask(image, contour):
    """
    Crop an image using a contour mask
    
    Args:
        image: Input image
        contour: Contour to use as mask
        
    Returns:
        Masked cropped image and top-left coordinates
    """
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [contour], 255)

    x, y, w, h = cv2.boundingRect(mask)

    cropped_image = image[y:y+h, x:x+w]
    cropped_mask = mask[y:y+h, x:x+w]

    masked_cropped_image = np.zeros_like(cropped_image)
    
    for c in range(3):
        masked_cropped_image[:, :, c] = cropped_image[:, :, c] * (cropped_mask // 255)

    return masked_cropped_image, (x, y)


def put_text(image, contour, text, color):
    """
    Put text at the center of a contour
    
    Args:
        image: Input image
        contour: Contour to place text in
        text: Text to display
        color: Text color
        
    Returns:
        Image with text
    """
    M = cv2.moments(contour)
    if M['m00'] != 0:
        cX = int(M['m10'] / M['m00'])
        cY = int(M['m01'] / M['m00'])
    else:
        cX, cY = 10, 10

    font = cv2.FONT_HERSHEY_SIMPLEX
    
    font_scale = 0.5
    font_thickness = 1
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]

    text_x = cX - text_size[0] // 3
    text_y = cY + text_size[1] // 3
    image = put_japanese_text(image, text, color, text_x, text_y)

    return image


def put_japanese_text(image, text, color, text_x, text_y):
    """
    Put Japanese text on an image
    
    Args:
        image: Input image (numpy array)
        text: Text to display
        color: Text color
        text_x: X coordinate
        text_y: Y coordinate
        
    Returns:
        Image with text
    """
    image_pil = Image.fromarray(image)
    draw = ImageDraw.Draw(image_pil)
    font_path = "Arial-Unicode.ttf"
    font = ImageFont.truetype(font_path, size=15)
    draw.text((text_x, text_y), text, font=font, fill=color)
    image = np.array(image_pil)
    return image


def remove_overlap_contours(contours, image_shape, threshold=0.9):
    """
    Remove overlapping contours
    
    Args:
        contours: List of contours
        image_shape: Shape of the image
        threshold: IoU threshold for overlap
        
    Returns:
        List of filtered contours
    """
    def compute_iou(mask1, mask2):
        intersection = np.logical_and(mask1, mask2).sum()
        area1 = mask1.sum()
        area2 = mask2.sum()

        if area1 == 0 or area2 == 0:
            return 0

        return max(intersection / area1, intersection / area2)

    num_masks = len(contours)
    masks = []
    new_contours = []

    for cnt in contours:
        cnt = cnt[0].xy[0].astype(int)
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [cnt.astype(np.int32)], -1, 1, thickness=cv2.FILLED)
        masks.append(mask)
        new_contours.append(cnt)

    keep = set(range(num_masks))

    for i in range(num_masks):
        for j in range(i + 1, num_masks):
            iou = compute_iou(masks[i], masks[j])
            if iou > threshold:
                if cv2.contourArea(new_contours[i]) > cv2.contourArea(new_contours[j]):
                    keep.discard(j)
                else:
                    keep.discard(i)

    return [new_contours[i] for i in keep]


def get_n_colors(n, pastel_factor=0.7):
    """
    Generate n distinct colors
    
    Args:
        n: Number of colors
        pastel_factor: Factor to make colors more pastel-like
        
    Returns:
        List of RGB colors
    """
    import distinctipy
    _colors = distinctipy.get_colors(n, pastel_factor=pastel_factor)
    colors = [(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)) for c in _colors]
    return colors 