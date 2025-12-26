"""
Custom Image Watermark & Deepfake Detection Demo
Use your own images from laptop!

Usage:
    python custom_image_demo.py --image path/to/your/image.jpg
"""

import argparse
import numpy as np
from PIL import Image, ImageFilter
import cv2
import torch
from torchvision import transforms, models
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


class CustomImageWatermarkDetector:
    def __init__(self, model_path='deepfake_detector_resnet18.pth', 
                 watermark_path='watermark.png'):
        self.device = 'cpu'
        self.model = self._load_model(model_path)
        self.watermark_path = watermark_path
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, path):
        """Load trained model"""
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def embed_watermark(self, image_path, output_path=None, alpha=60.0):
        """
        Embed watermark in your custom image
        
        Args:
            image_path: Path to your image
            output_path: Where to save watermarked image (optional)
            alpha: Watermark strength (default: 40.0)
        
        Returns:
            watermarked_image: numpy array
            metrics: dict with PSNR and SSIM
        """
        print(f"\n{'='*70}")
        print("STEP 1: EMBEDDING WATERMARK IN YOUR IMAGE")
        print(f"{'='*70}")
        
        # Load your image
        img = Image.open(image_path).convert('RGB')
        img_rgb = np.array(img)
        h, w = img_rgb.shape[:2]
        print(f"✓ Loaded your image: {image_path}")
        print(f"  Size: {w}×{h} pixels")
        
        # Prepare watermark
        wm = Image.open(self.watermark_path).convert('L')
        wm_scale = 0.25
        target_w = int(w * wm_scale)
        ratio = target_w / wm.width
        new_w = int(wm.width * ratio)
        new_h = int(wm.height * ratio)
        wm_resized = wm.resize((new_w, new_h), Image.BILINEAR)
        wm_blurred = wm_resized.filter(ImageFilter.GaussianBlur(radius=1.0))
        
        # Create mask
        mask = np.zeros((h, w), dtype=np.float32)
        x0 = (w - new_w) // 2
        y0 = (h - new_h) // 2
        mask[y0:y0+new_h, x0:x0+new_w] = np.array(wm_blurred).astype(np.float32) / 255.0
        print(f"✓ Prepared watermark: {new_w}×{new_h} pixels (centered)")
        
        # Convert to YCbCr and embed
        img_ycbcr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
        Y = img_ycbcr[:,:,0].astype(np.float32)
        Cb = img_ycbcr[:,:,1]
        Cr = img_ycbcr[:,:,2]
        
        # Embed watermark
        Y_watermarked = np.clip(Y + alpha * mask, 0, 255).astype(np.uint8)
        print(f"✓ Embedded watermark in Y channel (alpha={alpha})")
        
        # Convert back to RGB
        img_ycbcr_wm = np.stack([Y_watermarked, Cb, Cr], axis=2)
        img_rgb_wm = cv2.cvtColor(img_ycbcr_wm, cv2.COLOR_YCrCb2RGB)
        
        # Calculate quality metrics
        psnr_value = psnr(img_rgb, img_rgb_wm, data_range=255)
        ssim_value = ssim(img_rgb, img_rgb_wm, channel_axis=2, data_range=255)
        
        print(f"\n📊 Watermark Quality:")
        print(f"  PSNR: {psnr_value:.2f} dB", end="")
        if psnr_value > 40:
            print(" ✅ (Excellent - Invisible!)")
        elif psnr_value > 30:
            print(" ⚠️ (Good - Barely visible)")
        else:
            print(" ❌ (Poor - Visible)")
        
        print(f"  SSIM: {ssim_value:.4f}", end="")
        if ssim_value > 0.95:
            print(" ✅ (Excellent - Nearly identical!)")
        elif ssim_value > 0.90:
            print(" ⚠️ (Good)")
        else:
            print(" ❌ (Poor)")
        
        # Save watermarked image
        if output_path:
            Image.fromarray(img_rgb_wm).save(output_path)
            print(f"\n✓ Saved watermarked image: {output_path}")
        
        return img_rgb_wm, {'psnr': psnr_value, 'ssim': ssim_value}
    
    def detect_watermark(self, image_array):
        """
        Detect if image has watermark (deepfake detection)
        
        Args:
            image_array: numpy array of image
        
        Returns:
            dict with prediction results
        """
        print(f"\n{'='*70}")
        print("STEP 2: DETECTING WATERMARK (DEEPFAKE DETECTION)")
        print(f"{'='*70}")
        
        # Convert to PIL and preprocess
        img = Image.fromarray(image_array.astype('uint8'))
        x = self.transform(img).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            out = self.model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        
        prob_fake = float(probs[0])
        prob_authentic = float(probs[1])
        is_authentic = prob_authentic > prob_fake
        confidence = max(prob_fake, prob_authentic)
        
        print(f"🔍 Detection Results:")
        print(f"  Probability [FAKE - No Watermark]: {prob_fake:.4f} ({prob_fake*100:.2f}%)")
        print(f"  Probability [AUTHENTIC - Has Watermark]: {prob_authentic:.4f} ({prob_authentic*100:.2f}%)")
        print(f"\n  Final Prediction: ", end="")
        
        if is_authentic:
            print(f"✅ AUTHENTIC (Has Watermark)")
            print(f"  Confidence: {confidence*100:.2f}%")
            print(f"  → This image is REAL/AUTHENTIC")
        else:
            print(f"❌ FAKE (No Watermark)")
            print(f"  Confidence: {confidence*100:.2f}%")
            print(f"  → This image might be FAKE/DEEPFAKE")
        
        return {
            'is_authentic': is_authentic,
            'confidence': confidence,
            'prob_fake': prob_fake,
            'prob_authentic': prob_authentic
        }
    
    def process_custom_image(self, image_path, save_watermarked=True):
        """
        Complete workflow: Embed watermark and detect
        
        Args:
            image_path: Path to your custom image
            save_watermarked: Whether to save watermarked version
        """
        print(f"\n{'🎯'*35}")
        print("CUSTOM IMAGE WATERMARK & DEEPFAKE DETECTION")
        print(f"{'🎯'*35}")
        print(f"\nYour Image: {image_path}")
        
        # Generate output filename
        input_path = Path(image_path)
        output_path = input_path.parent / f"{input_path.stem}_watermarked{input_path.suffix}"
        
        # Step 1: Embed watermark
        img_watermarked, metrics = self.embed_watermark(image_path, 
                                                         output_path if save_watermarked else None)
        
        # Step 2: Detect watermark
        result = self.detect_watermark(img_watermarked)
        
        # Summary
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        print(f"\n✅ Watermark embedded successfully!")
        print(f"  Quality: PSNR={metrics['psnr']:.2f}dB, SSIM={metrics['ssim']:.4f}")
        
        if save_watermarked:
            print(f"\n✅ Watermarked image saved to:")
            print(f"  {output_path}")
        
        print(f"\n✅ Detection completed!")
        print(f"  Result: {'AUTHENTIC' if result['is_authentic'] else 'FAKE'}")
        print(f"  Confidence: {result['confidence']*100:.2f}%")
        
        print(f"\n{'🎉'*35}")
        print("DONE! Your image has been watermarked and tested!")
        print(f"{'🎉'*35}\n")
        
        return output_path, result


def main():
    parser = argparse.ArgumentParser(
        description='Watermark and detect deepfakes in your custom images'
    )
    parser.add_argument('--image', required=True, 
                       help='Path to your image (e.g., C:/Users/You/Pictures/photo.jpg)')
    parser.add_argument('--model', default='deepfake_detector_resnet18.pth',
                       help='Path to trained model')
    parser.add_argument('--watermark', default='watermark.png',
                       help='Path to watermark image')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save watermarked image')
    
    args = parser.parse_args()
    
    # Check if files exist
    if not Path(args.image).exists():
        print(f"❌ Error: Image not found: {args.image}")
        print("\nMake sure the path is correct!")
        print("Example: python custom_image_demo.py --image C:/Users/You/Pictures/photo.jpg")
        return
    
    if not Path(args.model).exists():
        print(f"❌ Error: Model not found: {args.model}")
        print("\nPlease train the model first:")
        print("python deepfake_training_pipeline.py --data_root dataset --epochs 25")
        return
    
    if not Path(args.watermark).exists():
        print(f"❌ Error: Watermark not found: {args.watermark}")
        return
    
    # Process image
    detector = CustomImageWatermarkDetector(args.model, args.watermark)
    output_path, result = detector.process_custom_image(args.image, 
                                                         save_watermarked=not args.no_save)


if __name__ == '__main__':
    main()
