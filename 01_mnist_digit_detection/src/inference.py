import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import MNISTNet
import numpy as np

def predict_and_show(model_path='../models/mnist_cnn.pth', n=10):
    device    = torch.device('cpu')
    model     = MNISTNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    test_set  = datasets.MNIST('./data', train=False, download=True, transform=transform)

    indices = np.random.choice(len(test_set), n, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            img, label = test_set[idx]
            pred = model(img.unsqueeze(0)).argmax(1).item()
            ax   = axes[i//5][i%5]
            ax.imshow(img.squeeze(), cmap='gray')
            color = 'green' if pred == label else 'red'
            ax.set_title(f"Réel:{label} Pred:{pred}", color=color)
            ax.axis('off')

    plt.suptitle("Prédictions MNIST", fontsize=14)
    plt.tight_layout(); plt.show()

if __name__ == '__main__':
    predict_and_show()
