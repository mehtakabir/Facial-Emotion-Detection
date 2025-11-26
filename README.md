# Emotion Detection using MobileNetV2

A deep learning-based facial emotion recognition system that classifies images into different emotional categories using transfer learning with MobileNetV2 architecture.

## Project Overview

This project implements an emotion detection model trained on the CK (Cohn-Kanade) dataset. The model uses a pre-trained MobileNetV2 as the base network with custom classification layers to predict emotions from facial images.

## Features

- Data quality validation and cleaning
- Duplicate detection and removal
- Outlier removal using statistical methods
- Class imbalance handling with computed class weights
- Two-phase training approach: frozen base training followed by fine-tuning
- Comprehensive data augmentation
- Real-time prediction on new images
- Detailed visualization of training metrics

## Dataset Structure

The dataset should be organized in the following directory structure:

```
nn/
├── emotion1/
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── emotion2/
│   ├── image1.png
│   └── ...
└── ...
```

Each folder represents an emotion class and contains corresponding facial images.

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Update the following configuration parameters in the code as needed:

- CK_FOLDER: Path to your dataset directory
- IMG_SIZE: Image dimension for model input (default: 224)
- BATCH_SIZE: Training batch size (default: 16)
- EPOCHS: Maximum training epochs (default: 80)
- MIN_SAMPLES_PER_CLASS: Minimum samples required per class (default: 50)

## Model Architecture

The model consists of:
- Base: MobileNetV2 pre-trained on ImageNet
- Custom classifier head with:
  - Batch normalization layers
  - Dropout layers for regularization
  - Dense layers: 512, 256, 128 neurons
  - L2 regularization to prevent overfitting
  - Softmax output layer

## Training Process

### Phase 1: Frozen Base Training
- Base MobileNetV2 layers are frozen
- Only classifier head is trained
- Learning rate: 0.001
- Epochs: 30

### Phase 2: Fine-tuning
- Top 30 layers of MobileNetV2 are unfrozen
- End-to-end fine-tuning
- Reduced learning rate: 0.00005
- Additional epochs: 50

## Accuracy Improvement Techniques

### 1. Data Quality Management
- Image quality validation before training
- Removal of corrupted, too small, or low-variance images
- Duplicate detection and elimination
- Statistical outlier removal (images beyond 3 standard deviations)

### 2. Data Augmentation
Enhanced augmentation pipeline includes:
- Rotation: up to 25 degrees
- Width and height shift: 15%
- Shear transformation: 15%
- Zoom: 20%
- Horizontal flip
- Brightness adjustment: 0.8 to 1.2 range
- Fill mode: nearest neighbor

### 3. Learning Rate Optimization
- Initial learning rate: 0.001 for frozen base training
- Fine-tuning learning rate: 0.00005 (reduced by 20x)
- ReduceLROnPlateau callback: reduces learning rate by 50% when validation loss plateaus
- Minimum learning rate: 1e-7

### 4. Class Imbalance Handling
- Computed class weights using balanced strategy
- Higher weights assigned to underrepresented classes
- Stratified train-test split maintains class distribution

### 5. Regularization Techniques
- Dropout layers: 0.5, 0.4, 0.3, 0.2 (progressive reduction)
- L2 kernel regularization: 0.005 on dense layers
- Batch normalization after each dense layer

### 6. Training Callbacks
- EarlyStopping: monitors validation accuracy with patience of 15 epochs
- ModelCheckpoint: saves best model based on validation accuracy
- ReduceLROnPlateau: adaptive learning rate reduction

### 7. Two-Phase Training Strategy
- Phase 1: Train only classifier head while freezing base model
- Phase 2: Fine-tune entire network with very low learning rate
- Prevents catastrophic forgetting of pre-trained features

## Usage

### Training the Model

Run the script to train the model:

```bash
python emotion_detection.py
```

The training process will:
1. Load and validate images
2. Apply data cleaning
3. Split data into train and test sets
4. Train the model in two phases
5. Save the best model and configuration
6. Generate training visualization plots

### Making Predictions

#### Single Image Prediction

```python
test_image = "path/to/your/image.png"
emotion, confidence = predict_emotion(test_image)
```

#### Batch Prediction

```python
image_paths = ["image1.png", "image2.png", "image3.png"]
results = predict_emotion_batch(image_paths)
```

## Output Files

After training, the following files are generated:

- emotion_model_cleaned.h5: Complete trained model
- emotion_weights_cleaned.h5: Model weights only
- emotion_model_cleaned.json: Model architecture in JSON
- emotion_config_cleaned.pkl: Configuration and metadata
- best_emotion_model.h5: Best model from training (based on validation accuracy)
- training_results_cleaned.png: Training metrics visualization

## Visualization

The training process generates a comprehensive visualization with four plots:

1. Model Accuracy: Training and validation accuracy over epochs
2. Model Loss: Training and validation loss over epochs
3. Confusion Matrix: Classification performance across all classes
4. Per-Class Accuracy: Individual accuracy for each emotion class

## Model Evaluation

The model provides:
- Training and test accuracy metrics
- Classification report with precision, recall, and F1-score
- Confusion matrix for detailed error analysis
- Per-class accuracy breakdown

## System Requirements

- Python 3.7 or higher
- TensorFlow 2.x
- Minimum 8GB RAM recommended
- GPU optional but recommended for faster training

## Notes

- The model uses CPU-optimized settings (unfreezing only 30 layers)
- For GPU training, you can unfreeze more layers for better accuracy
- Adjust batch size based on available memory
- Default test split is 15% to maximize training data

## Troubleshooting

- If encountering memory errors, reduce BATCH_SIZE
- For "image not found" errors, verify CK_FOLDER path
- If accuracy is low, ensure minimum samples per class requirement is met
- Check data quality issues in the console output during loading

## License

This project is provided as-is for educational and research purposes.

## Author

Kabir Mehta
