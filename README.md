# 🔍 Deepfake Detection Using Invisible Watermark

An AI-powered image authentication system that uses invisible digital watermarking and deep learning to identify potentially manipulated or unauthenticated images while preserving original image quality.

## 📌 Project Overview

With the rapid advancement of Artificial Intelligence, deepfake technology has made it increasingly difficult to distinguish authentic digital images from manipulated content.

This project introduces a proactive image authentication approach using **Invisible Digital Watermarking and Deep Learning**.

The system embeds an invisible watermark into the luminance channel of an image using the YCbCr colour space. A ResNet18 Convolutional Neural Network (CNN) is then trained to identify the embedded watermark and classify images based on its presence.

The primary objective is to improve digital image authenticity and verification without noticeably affecting visual quality.

## 🎯 Project Objectives

- Develop an invisible watermarking mechanism for digital images.
- Preserve original image quality during watermark embedding.
- Train a deep learning model to identify watermark patterns.
- Classify images as watermarked or non-watermarked.
- Evaluate model performance using image quality and classification metrics.

## ⚙️ System Architecture

The project consists of two major processes:

### 1. Watermark Embedding
- Input an original RGB image.
- Convert RGB into YCbCr colour space.
- Separate the luminance (Y) and chrominance (Cb, Cr) channels.
- Embed the invisible watermark into the Y channel.
- Reconstruct the image and convert it back to RGB.

### 2. Watermark Detection
- Extract the luminance channel from the input image.
- Pass the extracted image information to the trained ResNet18 classifier.
- Identify whether the watermark signature is present.
- Classify the image as watermarked or non-watermarked.

## 🔬 Methodology

The watermark is embedded into the luminance channel using the following equation:

`Y_new(x, y) = Y_old(x, y) + α × W(x, y)`

Where:

- **Y_old:** Original luminance value.
- **Y_new:** Modified luminance value.
- **α:** Watermark embedding strength.
- **W:** Normalized watermark mask.

The ResNet18 model learns subtle statistical patterns associated with watermark embedding that are not easily visible to the human eye.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning model development |
| ResNet18 | Watermark classification |
| OpenCV | Image processing |
| Scikit-image | Image quality evaluation |
| COCO Dataset | Training and testing images |

## 📊 Dataset

The project uses images from the **COCO Dataset**.

- Total images: 1,000
- Watermarked images: 500
- Non-watermarked images: 500
- Dataset distribution: 50% watermarked and 50% clean images.

The balanced dataset was prepared to help the model distinguish between watermarked and non-watermarked images.

## 📈 Results & Performance

The model was evaluated using classification performance and image quality metrics.

| Evaluation Metric | Result |
|---|---:|
| Watermarked Image Detection Rate | 92.6% |
| Average PSNR | ~41 dB |
| Average SSIM | 0.994 |
| Overall Classification Performance | ~70–76% |

### Key Findings

- The model successfully identified 463 out of 500 watermarked images.
- High PSNR values indicated minimal image distortion.
- SSIM values close to 1 indicated strong structural similarity between original and watermarked images.
- The model demonstrated better detection performance for watermarked images than for clean images.

**Note:** The 92.6% result represents the detection rate for watermarked images, not the overall classification accuracy.

## ⚠️ Limitations

- False positives occurred when certain clean images were incorrectly classified as watermarked.
- The model showed signs of overfitting.
- Detection performance needs improvement across more diverse datasets.
- The current implementation focuses on still-image authentication rather than video verification.

## 🚀 Future Improvements

- Expand the training dataset with more diverse image samples.
- Improve model generalization using regularization techniques.
- Reduce false-positive classifications.
- Experiment with alternative CNN architectures.
- Introduce more robust watermark detection under image compression and manipulation.
- Extend the framework to video authentication.

## 💡 Applications

Potential applications of watermark-based image authentication include:

- Digital media verification.
- Fake news and misinformation prevention.
- Image copyright protection.
- Digital forensic investigations.
- Authenticity verification for online content.

## 👨‍💻 Project Information

**Project Title:** Deepfake Detection Using Watermark

**Domain:** Artificial Intelligence | Machine Learning | Computer Vision

**Academic Project:** Bachelor of Technology – Computer Science & Engineering

**Institution:** SRM University-AP

**Project Guide:** Dr. Sanjay Kumar

## 📚 Conclusion

This project demonstrates how invisible digital watermarking combined with deep learning can provide a proactive approach to digital image authentication.

By embedding a machine-detectable watermark and using ResNet18 for verification, the system demonstrates promising results in identifying watermarked images while maintaining high visual quality.

Although further improvements are required to enhance generalization and reduce false positives, the approach provides a foundation for more reliable digital media authentication systems.

---

**If you find this project interesting, feel free to explore the repository and contribute to its development.**
