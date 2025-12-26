"""
Deepfake Detection using Watermark Authentication
==================================================
This system detects deepfakes by checking if images contain an authentic watermark.

Concept:
- REAL/AUTHENTIC images: Have embedded watermark (trained model detects watermark)
- FAKE/DEEPFAKE images: No watermark or corrupted watermark (model detects as clean)

Usage:
    python deepfake_detector_watermark.py --model deepfake_detector_resnet18.pth --image test.jpg
    python deepfake_detector_watermark.py --model deepfake_detector_resnet18.pth --folder test_images/
"""

import torch
import argparse
from PIL import Image
from torchvision import transforms, models
import numpy as np
from pathlib import Path
import json

class DeepfakeDetector:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, path):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def predict_single(self, image_path):
        """
        Predict if image is authentic (watermarked) or fake (no watermark)
        
        Returns:
            dict: {
                'is_authentic': bool,
                'confidence': float,
                'label': str,
                'probabilities': dict
            }
        """
        img = Image.open(image_path).convert('RGB')
        x = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            out = self.model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        
        # Class 0 = clean (no watermark) = FAKE
        # Class 1 = watermarked = AUTHENTIC
        is_watermarked = int(np.argmax(probs))
        confidence = float(probs[is_watermarked])
        
        return {
            'is_authentic': bool(is_watermarked),
            'confidence': confidence,
            'label': 'AUTHENTIC (Watermarked)' if is_watermarked else 'FAKE (No Watermark)',
            'probabilities': {
                'fake': float(probs[0]),
                'authentic': float(probs[1])
            }
        }
    
    def predict_batch(self, image_folder):
        """Predict multiple images in a folder"""
        folder = Path(image_folder)
        results = []
        
        for img_path in folder.glob('*.*'):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                try:
                    result = self.predict_single(img_path)
                    result['filename'] = img_path.name
                    results.append(result)
                    print(f"✓ {img_path.name}: {result['label']} ({result['confidence']:.2%})")
                except Exception as e:
                    print(f"✗ {img_path.name}: Error - {e}")
        
        return results
    
    def generate_report(self, results, output_file='detection_report.json'):
        """Generate detection report"""
        authentic_count = sum(1 for r in results if r['is_authentic'])
        fake_count = len(results) - authentic_count
        
        report = {
            'total_images': len(results),
            'authentic_images': authentic_count,
            'fake_images': fake_count,
            'authenticity_rate': authentic_count / len(results) if results else 0,
            'detailed_results': results
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"DEEPFAKE DETECTION REPORT")
        print(f"{'='*60}")
        print(f"Total Images Analyzed: {len(results)}")
        print(f"Authentic (Watermarked): {authentic_count} ({authentic_count/len(results)*100:.1f}%)")
        print(f"Fake (No Watermark): {fake_count} ({fake_count/len(results)*100:.1f}%)")
        print(f"\nReport saved to: {output_file}")
        
        return report


def main():
    parser = argparse.ArgumentParser(description='Deepfake Detection using Watermark Authentication')
    parser.add_argument('--model', required=True, help='Path to trained model (.pth)')
    parser.add_argument('--image', help='Single image to analyze')
    parser.add_argument('--folder', help='Folder of images to analyze')
    parser.add_argument('--output', default='detection_report.json', help='Output report file')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    
    args = parser.parse_args()
    
    if not args.image and not args.folder:
        print("Error: Provide either --image or --folder")
        return
    
    # Initialize detector
    detector = DeepfakeDetector(args.model, device=args.device)
    print(f"Loaded model: {args.model}")
    print(f"Device: {args.device}\n")
    
    if args.image:
        # Single image prediction
        result = detector.predict_single(args.image)
        print(f"\n{'='*60}")
        print(f"Image: {args.image}")
        print(f"Result: {result['label']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Probabilities:")
        print(f"  - Fake (No Watermark): {result['probabilities']['fake']:.2%}")
        print(f"  - Authentic (Watermarked): {result['probabilities']['authentic']:.2%}")
        print(f"{'='*60}")
    
    elif args.folder:
        # Batch prediction
        print(f"Analyzing images in: {args.folder}\n")
        results = detector.predict_batch(args.folder)
        if results:
            detector.generate_report(results, args.output)


if __name__ == '__main__':
    main()
