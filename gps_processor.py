"""
GPS Display Image Processing Service
This module processes GPS display images to extract data
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image
import json
import sys
import os
import argparse
from typing import Dict, Tuple, Optional, Any
import base64
from io import BytesIO

class ImprovedScreenDetector:
    def __init__(self, image_path=None, image_array=None):
        if image_path:
            self.original = cv2.imread(image_path)
        elif image_array is not None:
            self.original = image_array
        else:
            raise ValueError("Either image_path or image_array must be provided")
            
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        self.processed_images = {}

    def detect_lcd_screen(self, visualize=False):
        """Improved LCD screen detection using multiple techniques"""
        
        # Store original
        self.processed_images["1. Original"] = self.original
        
        # Method 1: Detect based on brightness difference
        screen_mask1 = self.detect_by_brightness()
        
        # Method 2: Detect based on color difference
        screen_mask2 = self.detect_by_color()
        
        # Method 3: Detect based on edge density
        screen_mask3 = self.detect_by_edge_density()
        
        # Combine methods
        combined_mask = cv2.bitwise_or(screen_mask1, cv2.bitwise_or(screen_mask2, screen_mask3))
        
        # Clean up the mask
        kernel = np.ones((5,5), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        combined_mask = self.fill_holes(combined_mask)
        
        self.processed_images["4. Combined Mask"] = combined_mask
        
        # Find the screen contour
        screen_contour = self.find_screen_contour(combined_mask)
        
        if screen_contour is not None:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(screen_contour)
            
            # Expand slightly to ensure we get all content
            margin = 10
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(self.gray.shape[1] - x, w + 2*margin)
            h = min(self.gray.shape[0] - y, h + 2*margin)
            
            # Extract screen region
            screen_region = self.gray[y:y+h, x:x+w]
            self.processed_images["5. Extracted Screen"] = screen_region
            
            # Apply perspective correction if needed
            corrected = self.correct_perspective_on_region(screen_region, screen_contour, (x, y))
            self.processed_images["6. Perspective Corrected"] = corrected
            
            return corrected, (x, y, w, h)
        else:
            # Fallback: use manual detection
            return self.manual_screen_detection()

    def detect_by_brightness(self):
        """Detect LCD screen based on brightness"""
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        _, bright_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        mean_brightness = np.mean(blurred)
        if mean_brightness > 127:
            bright_mask = cv2.bitwise_not(bright_mask)
            
        self.processed_images["2a. Brightness Mask"] = bright_mask
        return bright_mask

    def detect_by_color(self):
        """Detect LCD screen based on color difference"""
        lab = cv2.cvtColor(self.original, cv2.COLOR_BGR2LAB)
        Z = lab.reshape((-1, 3))
        Z = np.float32(Z)
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 3
        _, labels, centers = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        labels = labels.reshape((lab.shape[0], lab.shape[1]))
        
        cluster_means = []
        for i in range(K):
            mask = (labels == i).astype(np.uint8) * 255
            mean_val = cv2.mean(self.gray, mask=mask)[0]
            cluster_means.append((i, mean_val))
        
        cluster_means.sort(key=lambda x: x[1])
        lcd_cluster = cluster_means[-1][0]
        color_mask = (labels == lcd_cluster).astype(np.uint8) * 255
        
        self.processed_images["2b. Color Mask"] = color_mask
        return color_mask

    def detect_by_edge_density(self):
        """Detect LCD screen based on edge density"""
        edges = cv2.Canny(self.gray, 30, 100)
        
        kernel_size = 20
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        edge_density = cv2.filter2D(edges.astype(np.float32), -1, kernel)
        
        edge_density = (edge_density * 255 / edge_density.max()).astype(np.uint8)
        _, edge_mask = cv2.threshold(edge_density, 50, 255, cv2.THRESH_BINARY)
        
        self.processed_images["2c. Edge Density Mask"] = edge_mask
        return edge_mask

    def fill_holes(self, mask):
        """Fill holes in the mask"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, -1)
        return filled

    def find_screen_contour(self, mask):
        """Find the contour most likely to be the LCD screen"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        best_contour = None
        best_score = -1
        image_area = self.gray.shape[0] * self.gray.shape[1]
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < image_area * 0.05:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            area_ratio = area / image_area
            if 0.1 < area_ratio < 0.7:
                area_score = area_ratio
            else:
                area_score = 0
            
            aspect_ratio = w / h if h > 0 else 0
            if 0.5 < aspect_ratio < 2.0:
                aspect_score = 1.0
            else:
                aspect_score = 0.5
            
            center_x = x + w/2
            center_y = y + h/2
            dist_from_center = np.sqrt((center_x - self.gray.shape[1]/2)**2 + 
                                      (center_y - self.gray.shape[0]/2)**2)
            position_score = 1.0 - (dist_from_center / (self.gray.shape[0]/2))
            
            rect_area = w * h
            rectangularity = area / rect_area if rect_area > 0 else 0
            
            score = area_score * 0.3 + aspect_score * 0.2 + position_score * 0.3 + rectangularity * 0.2
            
            if score > best_score:
                best_score = score
                best_contour = contour
        
        return best_contour

    def correct_perspective_on_region(self, region, contour, offset):
        """Apply perspective correction to the detected region"""
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) == 4:
            pts = approx.reshape(4, 2) - np.array([offset[0], offset[1]])
            rect = self.order_points(pts.astype(np.float32))
            
            widthA = np.sqrt(((rect[2][0] - rect[3][0]) ** 2) + ((rect[2][1] - rect[3][1]) ** 2))
            widthB = np.sqrt(((rect[1][0] - rect[0][0]) ** 2) + ((rect[1][1] - rect[0][1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))
            
            heightA = np.sqrt(((rect[1][0] - rect[2][0]) ** 2) + ((rect[1][1] - rect[2][1]) ** 2))
            heightB = np.sqrt(((rect[0][0] - rect[3][0]) ** 2) + ((rect[0][1] - rect[3][1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))
            
            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")
            
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(region, M, (maxWidth, maxHeight))
            
            return warped
        
        return region

    def order_points(self, pts):
        """Order points in top-left, top-right, bottom-right, bottom-left order"""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def manual_screen_detection(self):
        """Fallback: Manual screen detection"""
        h, w = self.gray.shape
        
        margin_top = int(h * 0.15)
        margin_bottom = int(h * 0.25)
        margin_left = int(w * 0.1)
        margin_right = int(w * 0.1)
        
        screen_region = self.gray[margin_top:h-margin_bottom, margin_left:w-margin_right]
        
        return screen_region, (margin_left, margin_top,
                              w-margin_left-margin_right,
                              h-margin_top-margin_bottom)


class HybridSectionCaptureWithDefaults:
    """Enhanced Hybrid approach with default Interactive selection"""
    
    def __init__(self, default_coords=(220, 280, 340, 330)):
        self.default_coords = default_coords
        self.cache = {}
    
    def capture_with_fallback(self, image, target_value="3.60", section_hint="distance_center"):
        """Intelligent capture with multiple fallback strategies"""
        
        results = []
        
        # Strategy 0: Try default Interactive selection FIRST
        try:
            x1, y1, x2, y2 = self.default_coords
            
            # Validate coordinates are within image bounds
            h, w = image.shape[:2]
            if x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h:
                section = image[y1:y2, x1:x2]
                text = pytesseract.image_to_string(section, config='--psm 8').strip()
                
                confidence = 0.95 if target_value in text else 0.6
                
                results.append({
                    'method': 'interactive_default',
                    'section': section,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'text': text
                })
                
                if confidence >= 0.95:
                    return results[0]
        except Exception as e:
            pass
        
        # Additional fallback strategies can be added here
        
        # Select best result
        if results:
            best_result = max(results, key=lambda r: r['confidence'])
            return best_result
        
        return None

    def extract_multiple_sections(self, image, sections_config):
        """Extract multiple sections from the image"""
        extracted_data = {}
        
        for section_name, config in sections_config.items():
            coords = config.get('coords', self.default_coords)
            target_value = config.get('target_value', '')
            
            # Temporarily set coordinates for this section
            original_coords = self.default_coords
            self.default_coords = coords
            
            result = self.capture_with_fallback(image, target_value, section_name)
            
            if result:
                extracted_data[section_name] = {
                    'text': result['text'],
                    'confidence': result['confidence'],
                    'bbox': result['bbox'],
                    'method': result['method']
                }
            
            # Restore original coordinates
            self.default_coords = original_coords
        
        return extracted_data


class GPSImageProcessor:
    """Main processor class for GPS display images"""
    
    def __init__(self):
        self.detector = None
        self.capture = None
        
    def process_image(self, image_path=None, image_bytes=None, sections_config=None):
        """Process GPS display image and extract data"""
        
        try:
            # Load image
            if image_bytes:
                nparr = np.frombuffer(image_bytes, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            elif image_path:
                image = cv2.imread(image_path)
            else:
                raise ValueError("Either image_path or image_bytes must be provided")
            
            # Initialize detector
            self.detector = ImprovedScreenDetector(image_array=image)
            
            # Detect and extract LCD screen
            perspective_corrected, bbox = self.detector.detect_lcd_screen(visualize=False)
            
            # Convert to BGR for processing if needed
            if len(perspective_corrected.shape) == 2:
                perspective_corrected_bgr = cv2.cvtColor(perspective_corrected, cv2.COLOR_GRAY2BGR)
            else:
                perspective_corrected_bgr = perspective_corrected
            
            # Default sections configuration
            if sections_config is None:
                sections_config = {
                    'distance_center': {
                        'coords': (220, 280, 340, 330),
                        'target_value': '3.60'
                    },
                    'altitude': {
                        'coords': (50, 50, 200, 100),
                        'target_value': ''
                    },
                    'temperature': {
                        'coords': (250, 50, 400, 100),
                        'target_value': ''
                    }
                }
            
            # Initialize capture with defaults
            self.capture = HybridSectionCaptureWithDefaults()
            
            # Extract data from sections
            extracted_data = self.capture.extract_multiple_sections(
                perspective_corrected_bgr, 
                sections_config
            )
            
            # Prepare response
            response = {
                'success': True,
                'screen_detected': True,
                'screen_bbox': {
                    'x': int(bbox[0]),
                    'y': int(bbox[1]),
                    'width': int(bbox[2]),
                    'height': int(bbox[3])
                },
                'extracted_data': extracted_data,
                'perspective_corrected_shape': perspective_corrected.shape
            }
            
            # Optionally encode the perspective corrected image
            _, buffer = cv2.imencode('.png', perspective_corrected)
            response['perspective_corrected_image'] = base64.b64encode(buffer).decode('utf-8')
            
            return response
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'screen_detected': False,
                'extracted_data': {}
            }


def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(description='Process GPS display images')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--config', type=str, help='JSON config for sections')
    parser.add_argument('--output', type=str, help='Output JSON file path')
    
    args = parser.parse_args()
    
    # Load configuration if provided
    sections_config = None
    if args.config:
        with open(args.config, 'r') as f:
            sections_config = json.load(f)
    
    # Process image
    processor = GPSImageProcessor()
    result = processor.process_image(image_path=args.image, sections_config=sections_config)
    
    # Output result
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    # Check if called with stdin (for pipe communication)
    if not sys.stdin.isatty():
        # Read JSON from stdin
        input_data = json.loads(sys.stdin.read())
        
        # Decode base64 image
        image_bytes = base64.b64decode(input_data['image'])
        sections_config = input_data.get('sections_config')
        
        # Process
        processor = GPSImageProcessor()
        result = processor.process_image(image_bytes=image_bytes, sections_config=sections_config)
        
        # Output JSON to stdout
        print(json.dumps(result))
    else:
        # Command-line mode
        main()
