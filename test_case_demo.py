"""
Complete Test Case: Watermark Embedding and Deepfake Detection
Demonstrates the entire pipeline with a real image from the dataset
"""

import numpy as np
from PIL import Image, ImageFilter
import cv2
import torch
from torchvision import transforms, models
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

class WatermarkTestCase:
    def __init__(self, model_path='deepfake_detector_resnet18.pth'):
        self.device = 'cpu'
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, path):
        """Load trained ResNet18 model"""
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def embed_watermark(self, image_path, watermark_path, alpha=40.0):
        """
        Step 1: Embed invisible watermark in image
        """
        print("\n" + "="*70)
        print("STEP 1: EMBEDDING WATERMARK")
        print("="*70)
        
        # Load original image
        img = Image.open(image_path).convert('RGB')
        img_rgb = np.array(img)
        h, w = img_rgb.shape[:2]
        print(f"✓ Loaded original image: {image_path}")
        print(f"  Size: {w}×{h} pixels")
        
        # Prepare watermark
        wm = Image.open(watermark_path).convert('L')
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
        print(f"✓ Prepared watermark mask")
        print(f"  Watermark size: {new_w}×{new_h} pixels (25% of image)")
        print(f"  Position: Centered")
        
        # Convert to YCbCr
        img_ycbcr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
        Y = img_ycbcr[:,:,0].astype(np.float32)
        Cb = img_ycbcr[:,:,1]
        Cr = img_ycbcr[:,:,2]
        print(f"✓ Converted to YCbCr color space")
        
        # Embed watermark in Y channel
        Y_watermarked = np.clip(Y + alpha * mask, 0, 255).astype(np.uint8)
        print(f"✓ Embedded watermark in Y (luminance) channel")
        print(f"  Formula: Y_new = Y_old + ({alpha} × watermark_mask)")
        
        # Convert back to RGB
        img_ycbcr_wm = np.stack([Y_watermarked, Cb, Cr], axis=2)
        img_rgb_wm = cv2.cvtColor(img_ycbcr_wm, cv2.COLOR_YCrCb2RGB)
        print(f"✓ Converted back to RGB")
        
        # Calculate quality metrics
        psnr_value = psnr(img_rgb, img_rgb_wm, data_range=255)
        ssim_value = ssim(img_rgb, img_rgb_wm, channel_axis=2, data_range=255)
        
        print(f"\n📊 Quality Metrics:")
        print(f"  PSNR: {psnr_value:.2f} dB (>40 = excellent, invisible)")
        print(f"  SSIM: {ssim_value:.4f} (>0.95 = nearly identical)")
        
        if psnr_value > 40:
            print(f"  ✅ Watermark is INVISIBLE to human eyes!")
        
        return img_rgb, img_rgb_wm, psnr_value, ssim_value
    
    def detect_watermark(self, image_array):
        """
        Step 2: Detect if image has watermark (deepfake detection)
        """
        print("\n" + "="*70)
        print("STEP 2: DETECTING WATERMARK (DEEPFAKE DETECTION)")
        print("="*70)
        
        # Convert numpy array to PIL Image
        img = Image.fromarray(image_array.astype('uint8'))
        
        # Preprocess
        x = self.transform(img).unsqueeze(0).to(self.device)
        print(f"✓ Preprocessed image for neural network")
        print(f"  Resized to: 224×224")
        print(f"  Normalized with ImageNet statistics")
        
        # Predict
        with torch.no_grad():
            out = self.model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        
        print(f"✓ Fed through ResNet18 CNN")
        print(f"  Model parameters: 11.7M")
        print(f"  Trained on: 1000 COCO images")
        
        # Interpret results
        prob_fake = float(probs[0])
        prob_authentic = float(probs[1])
        is_authentic = prob_authentic > prob_fake
        confidence = max(prob_fake, prob_authentic)
        
        print(f"\n🔍 Detection Results:")
        print(f"  Probability [FAKE - No Watermark]: {prob_fake:.4f} ({prob_fake*100:.2f}%)")
        print(f"  Probability [AUTHENTIC - Has Watermark]: {prob_authentic:.4f} ({prob_authentic*100:.2f}%)")
        print(f"\n  Final Prediction: ", end="")
        
        if is_authentic:
            print(f"✅ AUTHENTIC (Watermarked)")
            print(f"  Confidence: {confidence*100:.2f}%")
            print(f"  Interpretation: This image contains our watermark")
            print(f"                  → Likely a REAL image from our organization")
        else:
            print(f"❌ FAKE (No Watermark)")
            print(f"  Confidence: {confidence*100:.2f}%")
            print(f"  Interpretation: This image does NOT contain our watermark")
            print(f"                  → Likely a DEEPFAKE or unauthorized copy")
        
        return is_authentic, confidence, prob_fake, prob_authentic
    
    def run_complete_test(self, original_image_path, watermark_path):
        """
        Complete test case: Embed watermark and detect it
        """
        print("\n" + "🎯"*35)
        print("COMPLETE TEST CASE: WATERMARK-BASED DEEPFAKE DETECTION")
        print("🎯"*35)
        print(f"\nTest Image: {original_image_path}")
        print(f"Watermark: {watermark_path}")
        
        # Step 1: Embed watermark
        img_original, img_watermarked, psnr_val, ssim_val = self.embed_watermark(
            original_image_path, watermark_path
        )
        
        # Step 2: Test detection on ORIGINAL (no watermark)
        print("\n" + "─"*70)
        print("TEST A: Detecting ORIGINAL image (should be FAKE - no watermark)")
        print("─"*70)
        is_auth_orig, conf_orig, prob_f_orig, prob_a_orig = self.detect_watermark(img_original)
        
        # Step 3: Test detection on WATERMARKED
        print("\n" + "─"*70)
        print("TEST B: Detecting WATERMARKED image (should be AUTHENTIC)")
        print("─"*70)
        is_auth_wm, conf_wm, prob_f_wm, prob_a_wm = self.detect_watermark(img_watermarked)
        
        # Summary
        print("\n" + "="*70)
        print("FINAL SUMMARY")
        print("="*70)
        
        print(f"\n📋 Watermark Embedding:")
        print(f"  Quality: PSNR={psnr_val:.2f}dB, SSIM={ssim_val:.4f}")
        print(f"  Status: {'✅ Invisible' if psnr_val > 40 else '⚠️ Visible'}")
        
        print(f"\n📋 Detection Results:")
        print(f"\n  Original Image (No Watermark):")
        print(f"    Predicted: {'AUTHENTIC ❌ (Wrong!)' if is_auth_orig else 'FAKE ✅ (Correct!)'}")
        print(f"    Confidence: {conf_orig*100:.2f}%")
        print(f"    Expected: FAKE (because no watermark)")
        
        print(f"\n  Watermarked Image:")
        print(f"    Predicted: {'AUTHENTIC ✅ (Correct!)' if is_auth_wm else 'FAKE ❌ (Wrong!)'}")
        print(f"    Confidence: {conf_wm*100:.2f}%")
        print(f"    Expected: AUTHENTIC (because has watermark)")
        
        # Verdict
        print(f"\n🎯 VERDICT:")
        correct_orig = not is_auth_orig  # Should be fake
        correct_wm = is_auth_wm  # Should be authentic
        
        if correct_orig and correct_wm:
            print(f"  ✅✅ PERFECT! Both detections correct!")
            print(f"  The system successfully:")
            print(f"    1. Embedded invisible watermark")
            print(f"    2. Detected watermark in watermarked image")
            print(f"    3. Did NOT detect watermark in original image")
        elif correct_wm:
            print(f"  ✅ GOOD! Watermarked image detected correctly")
            print(f"  ⚠️ Original image misclassified (false positive)")
        elif correct_orig:
            print(f"  ✅ GOOD! Original image detected correctly")
            print(f"  ⚠️ Watermarked image misclassified (false negative)")
        else:
            print(f"  ❌ POOR! Both detections incorrect")
            print(f"  Model needs improvement")
        
        # Create visualization
        self.create_visualization(
            img_original, img_watermarked,
            is_auth_orig, conf_orig, prob_f_orig, prob_a_orig,
            is_auth_wm, conf_wm, prob_f_wm, prob_a_wm,
            psnr_val, ssim_val
        )
        
        return {
            'original': {'is_authentic': is_auth_orig, 'confidence': conf_orig},
            'watermarked': {'is_authentic': is_auth_wm, 'confidence': conf_wm},
            'quality': {'psnr': psnr_val, 'ssim': ssim_val}
        }
    
    def create_visualization(self, img_orig, img_wm, 
                            is_auth_o, conf_o, pf_o, pa_o,
                            is_auth_w, conf_w, pf_w, pa_w,
                            psnr_val, ssim_val):
        """Create visual comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Complete Test Case: Watermark Embedding & Detection', 
                     fontsize=16, fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(img_orig)
        axes[0, 0].set_title('Original Image\n(No Watermark)', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Watermarked image
        axes[0, 1].imshow(img_wm)
        axes[0, 1].set_title(f'Watermarked Image\nPSNR: {psnr_val:.2f}dB, SSIM: {ssim_val:.4f}', 
                            fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Detection result - Original
        axes[1, 0].barh(['FAKE\n(No WM)', 'AUTHENTIC\n(Has WM)'], [pf_o, pa_o], 
                       color=['red' if not is_auth_o else 'lightcoral', 
                              'lightgreen' if is_auth_o else 'green'])
        axes[1, 0].set_xlim([0, 1])
        axes[1, 0].set_xlabel('Probability')
        axes[1, 0].set_title(f'Detection: Original Image\n{"✅ FAKE" if not is_auth_o else "❌ AUTHENTIC"} ({conf_o*100:.1f}%)', 
                            fontsize=12, fontweight='bold')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Detection result - Watermarked
        axes[1, 1].barh(['FAKE\n(No WM)', 'AUTHENTIC\n(Has WM)'], [pf_w, pa_w], 
                       color=['lightcoral' if not is_auth_w else 'red', 
                              'green' if is_auth_w else 'lightgreen'])
        axes[1, 1].set_xlim([0, 1])
        axes[1, 1].set_xlabel('Probability')
        axes[1, 1].set_title(f'Detection: Watermarked Image\n{"✅ AUTHENTIC" if is_auth_w else "❌ FAKE"} ({conf_w*100:.1f}%)', 
                            fontsize=12, fontweight='bold')
        axes[1, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('test_case_results.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved visualization: test_case_results.png")


if __name__ == '__main__':
    import os
    
    # Find a sample image from dataset
    sample_image = None
    if os.path.exists('dataset/original'):
        images = list(Path('dataset/original').glob('*.jpg'))
        if images:
            sample_image = str(images[0])
    
    if not sample_image:
        print("❌ No images found in dataset/original/")
        exit(1)
    
    if not os.path.exists('watermark.png'):
        print("❌ watermark.png not found")
        exit(1)
    
    if not os.path.exists('deepfake_detector_resnet18.pth'):
        print("❌ Model file not found")
        exit(1)
    
    # Run complete test case
    tester = WatermarkTestCase('deepfake_detector_resnet18.pth')
    results = tester.run_complete_test(sample_image, 'watermark.png')
    
    print("\n" + "🎉"*35)
    print("TEST CASE COMPLETE!")
    print("🎉"*35)
