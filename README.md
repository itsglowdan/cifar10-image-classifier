# cifar10-image-classifier
Classifying images into 10 categories (animals, vehicles, etc.) using a fine-tuned Vision Transformer (ViT) pre-trained on ImageNet-21k
# Fine-Tuning Vision Transformer (ViT) on CIFAR-10

## About This Project
I fine-tuned a pre-trained Vision Transformer (ViT) model on the CIFAR-10 dataset for image classification. The model was originally pre-trained on ImageNet-21k, and I adapted it to classify images into 10 categories. I also compared the results with BEiT, another vision transformer by Microsoft.

## Dataset
- **Source:** CIFAR-10 (loaded via HuggingFace Datasets)
- **Training samples:** 4,500 (subset)
- **Validation samples:** 500
- **Test samples:** 2,000
- **Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## What I Did

### Preprocessing
I used the ViT image processor from HuggingFace to prepare the images. For training, I applied data augmentation including random resized cropping and horizontal flipping. For validation and testing, I used center cropping only.

### Fine-Tuning Strategy
Instead of training the entire model from scratch, I froze most of the layers and only unfroze the last 3 encoder layers plus the classification head. This significantly reduces training time while still allowing the model to adapt to CIFAR-10.

- Trainable parameters: only a fraction of the total 85M+ parameters
- Base model: google/vit-base-patch16-224-in21k

### Training
- Optimizer: AdamW (lr=2e-5, weight_decay=0.01)
- Epochs: 3
- Batch Size: 10 (train) / 4 (eval)
- Evaluation: done at the end of each epoch
- Best model saved based on accuracy

### Inference Comparison
I compared predictions from three models on the same test image:
1. ViT before fine-tuning
2. ViT after fine-tuning
3. BEiT (microsoft/beit-base-patch16-224) without fine-tuning

## Results

- **Test Accuracy:** ~0.975%

> Note: Replace XX% with the actual accuracy from the notebook output.

### Confusion Matrix
The confusion matrix below shows how the model performed across all 10 classes.

<img src="conf_matrix.png" width="500">
## Tools Used
- Python 3
- PyTorch
- HuggingFace Transformers and Datasets
- Scikit-learn
- Google Colab

## How to Run
1. Open the notebook in Google Colab
2. Run all cells in order — the dataset downloads automatically via HuggingFace

## Project Structure
```
vit-finetuning-cifar10/
├── README.md
├── ViT_Finetuning_CIFAR10.ipynb
└── confusion_matrix.png
```
## Author
**Dana Asubaie** — [GitHub](https://github.com/itsglowdan)
