"""
Predict script: load saved PyTorch model and predict whether an image is clean or watermarked.
Usage:
    python predict.py --model deepfake_detector_resnet18.pth --image sample.jpg
"""

import torch, sys
from PIL import Image
from torchvision import transforms, models
import numpy as np
from pathlib import Path

def load_model(path, device):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device); model.eval()
    return model

def predict(image_path, model, device):
    tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                             transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    img = Image.open(image_path).convert('RGB')
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
    label = int(np.argmax(probs))
    return label, float(probs[label])

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--image', required=True)
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.model, device)
    label, conf = predict(args.image, model, device)
    names = ['clean','watermarked']
    print(f'Prediction: {names[label]} (confidence {conf:.4f})')
