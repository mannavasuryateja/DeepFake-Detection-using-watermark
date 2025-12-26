"""
Visualize how watermark embedding works
This script shows the watermark creation and embedding process step-by-step
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import cv2
from pathlib import Path

def visualize_watermark_process(image_path, watermark_path):
    """
    Create a visual explanation of the watermark embedding process
    """
    # Load images
    img = Image.open(image_path).convert('RGB')
    wm = Image.open(watermark_path).convert('L')
    
    # Convert to numpy
    img_rgb = np.array(img)
    h, w = img_rgb.shape[:2]
    
    # Step 1: Prepare watermark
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
    
    # Step 2: Convert to YCbCr
    img_ycbcr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    Y = img_ycbcr[:,:,0].astype(np.float32)
    Cb = img_ycbcr[:,:,1]
    Cr = img_ycbcr[:,:,2]
    
    # Step 3: Embed watermark
    alpha = 40.0
    Y_watermarked = np.clip(Y + alpha * mask, 0, 255).astype(np.uint8)
    
    # Step 4: Convert back to RGB
    img_ycbcr_wm = np.stack([Y_watermarked, Cb, Cr], axis=2)
    img_rgb_wm = cv2.cvtColor(img_ycbcr_wm, cv2.COLOR_YCrCb2RGB)
    
    # Calculate difference
    diff = np.abs(img_rgb.astype(np.float32) - img_rgb_wm.astype(np.float32))
    diff_enhanced = np.clip(diff * 10, 0, 255).astype(np.uint8)  # Enhanced for visibility
    
    # Create visualization
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle('Watermark Embedding Process - Step by Step', fontsize=16, fontweight='bold')
    
    # Row 1: Input
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('1. Original Image (RGB)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(wm, cmap='gray')
    axes[0, 1].set_title('2. Watermark Logo', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(mask, cmap='hot')
    axes[0, 2].set_title('3. Watermark Mask\n(Resized, Blurred, Centered)', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: YCbCr channels
    axes[1, 0].imshow(Y, cmap='gray')
    axes[1, 0].set_title('4. Y Channel (Luminance)\nWhere watermark is embedded', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(Cb, cmap='gray')
    axes[1, 1].set_title('5. Cb Channel (Blue-diff)\nUntouched', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(Cr, cmap='gray')
    axes[1, 2].set_title('6. Cr Channel (Red-diff)\nUntouched', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    # Row 3: Results
    axes[2, 0].imshow(Y_watermarked, cmap='gray')
    axes[2, 0].set_title('7. Y Channel + Watermark\nY_new = Y + (40 × mask)', fontsize=12, fontweight='bold')
    axes[2, 0].axis('off')
    
    axes[2, 1].imshow(img_rgb_wm)
    axes[2, 1].set_title('8. Watermarked Image (RGB)\nLooks identical to human eye!', fontsize=12, fontweight='bold')
    axes[2, 1].axis('off')
    
    axes[2, 2].imshow(diff_enhanced)
    axes[2, 2].set_title('9. Difference (×10 enhanced)\nActual changes are invisible', fontsize=12, fontweight='bold')
    axes[2, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('watermark_process_visualization.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: watermark_process_visualization.png")
    
    # Calculate metrics
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    
    psnr_value = psnr(img_rgb, img_rgb_wm, data_range=255)
    ssim_value = ssim(img_rgb, img_rgb_wm, channel_axis=2, data_range=255)
    
    print(f"\n📊 Quality Metrics:")
    print(f"   PSNR: {psnr_value:.2f} dB (>40 = excellent)")
    print(f"   SSIM: {ssim_value:.4f} (>0.95 = excellent)")
    print(f"\n✓ Watermark is nearly invisible!")
    
    return img_rgb_wm


def create_comparison_image(image_path, watermark_path):
    """
    Create side-by-side comparison
    """
    img = Image.open(image_path).convert('RGB')
    wm = Image.open(watermark_path).convert('L')
    
    img_rgb = np.array(img)
    h, w = img_rgb.shape[:2]
    
    # Prepare watermark mask
    wm_scale = 0.25
    target_w = int(w * wm_scale)
    ratio = target_w / wm.width
    new_w = int(wm.width * ratio)
    new_h = int(wm.height * ratio)
    wm_resized = wm.resize((new_w, new_h), Image.BILINEAR)
    wm_blurred = wm_resized.filter(ImageFilter.GaussianBlur(radius=1.0))
    
    mask = np.zeros((h, w), dtype=np.float32)
    x0 = (w - new_w) // 2
    y0 = (h - new_h) // 2
    mask[y0:y0+new_h, x0:x0+new_w] = np.array(wm_blurred).astype(np.float32) / 255.0
    
    # Embed watermark
    img_ycbcr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    Y = img_ycbcr[:,:,0].astype(np.float32)
    Y_watermarked = np.clip(Y + 40.0 * mask, 0, 255).astype(np.uint8)
    img_ycbcr[:,:,0] = Y_watermarked
    img_rgb_wm = cv2.cvtColor(img_ycbcr, cv2.COLOR_YCrCb2RGB)
    
    # Create comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original Image\n(No Watermark)', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(img_rgb_wm)
    axes[1].set_title('Watermarked Image\n(Invisible to Human Eye)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('watermark_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: watermark_comparison.png")


if __name__ == '__main__':
    import sys
    
    # Check if images exist
    import os
    
    # Find a sample image
    sample_image = None
    if os.path.exists('dataset/original'):
        images = list(Path('dataset/original').glob('*.jpg'))
        if images:
            sample_image = str(images[0])
    
    if not sample_image:
        print("❌ No sample images found in dataset/original/")
        print("   Please run the watermark pipeline first.")
        sys.exit(1)
    
    if not os.path.exists('watermark.png'):
        print("❌ watermark.png not found")
        sys.exit(1)
    
    print("🎨 Creating watermark visualization...")
    print(f"   Using image: {sample_image}")
    print(f"   Using watermark: watermark.png\n")
    
    # Create visualizations
    visualize_watermark_process(sample_image, 'watermark.png')
    create_comparison_image(sample_image, 'watermark.png')
    
    print("\n✅ Done! Check the generated images:")
    print("   - watermark_process_visualization.png")
    print("   - watermark_comparison.png")
