# EcoSync Google Colab Setup Guide

## Complete Colab Notebook Template

### 1. Basic Setup Cell

```python
# =============================================================================
# EcoSync Google Colab Setup
# =============================================================================

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Check GPU availability
import torch
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Install system dependencies
!apt-get update -qq
!apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgstreamer1.0-0 \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    libsndfile1 \
    ffmpeg

# Install Python packages
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install -q opencv-python-headless mediapipe transformers
!pip install -q pyttsx3 soundfile librosa pandas scikit-learn
!pip install -q matplotlib seaborn tqdm tensorboard
!pip install -q nltk pillow albumentations
!pip install -q git+https://github.com/pyannote/pyannote-audio.git

print("✅ Dependencies installed successfully!")
```

### 2. Project Setup Cell

```python
# =============================================================================
# Project Setup
# =============================================================================

import os
import sys
import shutil
from pathlib import Path

# Create project directory structure
project_dir = Path('/content/echosync')
data_dir = project_dir / 'data'
output_dir = Path('/content/drive/MyDrive/echosync_output')

# Create directories
dirs_to_create = [
    project_dir,
    data_dir / 'raw' / 'isl_videos',
    data_dir / 'raw' / 'emotion_videos',
    data_dir / 'processed' / 'frames',
    data_dir / 'processed' / 'landmarks',
    data_dir / 'processed' / 'emotions',
    data_dir / 'processed' / 'sequences',
    data_dir / 'models',
    data_dir / 'splits',
    output_dir
]

for dir_path in dirs_to_create:
    dir_path.mkdir(parents=True, exist_ok=True)

print(f"✅ Project directory created at: {project_dir}")
print(f"✅ Output directory created at: {output_dir}")

# Change to project directory
os.chdir(project_dir)

# Clone or create project files
if not (project_dir / 'echosync').exists():
    print("📥 Cloning EcoSync repository...")
    !git clone https://github.com/your-username/echosync.git .
else:
    print("📁 EcoSync repository already exists")

# Install EcoSync package
!pip install -e .

# Add to Python path
sys.path.append(str(project_dir))

print("✅ Project setup complete!")
```

### 3. Data Upload Cell

```python
# =============================================================================
# Data Upload and Setup
# =============================================================================

from google.colab import files
import zipfile
import gdown

# Option 1: Upload sample data
print("📤 Upload your ISL dataset (ZIP format)...")
uploaded = files.upload()

for filename in uploaded.keys():
    if filename.endswith('.zip'):
        print(f"📂 Extracting {filename}...")
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall('data/raw/')
        print(f"✅ Extracted {filename}")

# Option 2: Download sample dataset (if available)
sample_data_url = "https://drive.google.com/uc?id=YOUR_SAMPLE_DATA_ID"
sample_data_path = "data/raw/sample_dataset.zip"

if not os.path.exists(sample_data_path):
    print("📥 Downloading sample dataset...")
    gdown.download(sample_data_url, sample_data_path, quiet=False)
    
    print("📂 Extracting sample dataset...")
    with zipfile.ZipFile(sample_data_path, 'r') as zip_ref:
        zip_ref.extractall('data/raw/')
    print("✅ Sample dataset extracted")

# Verify data structure
print("\n📊 Data structure:")
!find data/raw -type f -name "*.mp4" | head -10
print(f"Total videos: {len(list(Path('data/raw').rglob('*.mp4')))}")
```

### 4. Configuration Cell

```python
# =============================================================================
# Configuration
# =============================================================================

import torch
import numpy as np
from echosync.config import Config

# Create Colab-optimized configuration
class ColabConfig(Config):
    # Device settings
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Reduced batch sizes for Colab memory limits
    BATCH_SIZE = 8 if torch.cuda.is_available() else 4
    SEQUENCE_LENGTH = 15  # Reduced from 30
    
    # Data paths
    DATA_DIR = "/content/echosync/data"
    OUTPUT_DIR = "/content/drive/MyDrive/echosync_output"
    
    # Model settings
    MODEL_PATHS = {
        "spatial_stream": "/content/echosync/data/models/spatial_stream.pth",
        "affective_stream": "/content/echosync/data/models/affective_stream.pth",
        "temporal_integration": "/content/echosync/data/models/temporal_integration.pth",
        "nlg_model": "/content/echosync/data/models/nlg_model.pth"
    }
    
    # Training settings
    EPOCHS = 20  # Reduced for demo
    LEARNING_RATE = 1e-4
    SAVE_INTERVAL = 5
    
    # Performance settings
    TARGET_LATENCY_MS = 150  # Increased for Colab
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_DIR = "/content/echosync/logs"

# Initialize configuration
config = ColabConfig()
print(f"✅ Configuration initialized")
print(f"🔧 Device: {config.DEVICE}")
print(f"📊 Batch size: {config.BATCH_SIZE}")
print(f"🎬 Sequence length: {config.SEQUENCE_LENGTH}")
```

### 5. Data Preprocessing Cell

```python
# =============================================================================
# Data Preprocessing
# =============================================================================

import cv2
import numpy as np
from tqdm.auto import tqdm
import mediapipe as mp
from echosync.utils.preprocessing import FrameProcessor, LandmarkExtractor

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def preprocess_videos(input_dir, output_dir):
    """Preprocess videos: extract frames and landmarks"""
    
    # Initialize processors
    frame_processor = FrameProcessor(config)
    landmark_extractor = LandmarkExtractor(config)
    
    video_files = list(Path(input_dir).rglob("*.mp4"))
    
    print(f"🎬 Processing {len(video_files)} videos...")
    
    for video_path in tqdm(video_files, desc="Processing videos"):
        try:
            # Extract frames
            frames = frame_processor.extract_frames(str(video_path))
            
            # Extract landmarks
            landmarks = landmark_extractor.extract_landmarks_batch(frames)
            
            # Save processed data
            output_path = output_dir / video_path.parent.name / video_path.stem
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save landmarks
            np.save(output_path / "landmarks.npy", landmarks)
            
            # Save sample frame for visualization
            if len(frames) > 0:
                cv2.imwrite(str(output_path / "sample_frame.jpg"), frames[0])
                
        except Exception as e:
            print(f"❌ Error processing {video_path}: {str(e)}")
    
    print("✅ Video preprocessing complete!")

# Run preprocessing
if os.path.exists("data/raw/isl_videos"):
    preprocess_videos("data/raw/isl_videos", "data/processed/landmarks")
else:
    print("⚠️ No ISL videos found. Please upload data first.")
```

### 6. Model Training Cell

```python
# =============================================================================
# Model Training
# =============================================================================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from echosync.models.cnn_models import HandLandmarkNet, EmotionRecognitionNet
from echosync.models.lstm_models import TemporalLSTM
from echosync.train import EchoSyncTrainer

def train_spatial_stream():
    """Train the spatial stream model"""
    print("🎯 Training Spatial Stream...")
    
    model = HandLandmarkNet(config).to(config.DEVICE)
    trainer = EchoSyncTrainer(config)
    
    # Load training data
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False
    )
    
    # Train model
    history = trainer.train_model(
        model, train_loader, val_loader, 
        save_path="data/models/spatial_stream.pth"
    )
    
    return model, history

def train_affective_stream():
    """Train the affective stream model"""
    print("😊 Training Affective Stream...")
    
    model = EmotionRecognitionNet(config).to(config.DEVICE)
    trainer = EchoSyncTrainer(config)
    
    # Load emotion data
    # ... (similar to spatial stream)
    
    return model

def train_temporal_integration():
    """Train temporal integration model"""
    print("⏰ Training Temporal Integration...")
    
    model = TemporalLSTM(config).to(config.DEVICE)
    trainer = EchoSyncTrainer(config)
    
    # Load sequence data
    # ... (similar to above)
    
    return model

# Train models (uncomment to run)
# spatial_model, spatial_history = train_spatial_stream()
# affective_model = train_affective_stream()
# temporal_model = train_temporal_integration()

print("🎓 Model training ready (uncomment to run)")
```

### 7. Demo and Testing Cell

```python
# =============================================================================
# Demo and Testing
# =============================================================================

from echosync.main import EchoSyncPipeline
import matplotlib.pyplot as plt
import time

def run_demo():
    """Run EcoSync demo"""
    print("🚀 Starting EcoSync Demo...")
    
    # Initialize pipeline
    pipeline = EchoSyncPipeline(config)
    
    # Create test data (synthetic for demo)
    test_frames = []
    for i in range(config.SEQUENCE_LENGTH):
        # Create random frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        test_frames.append(frame)
    
    print(f"📹 Created {len(test_frames)} test frames")
    
    # Process frames
    start_time = time.time()
    results = pipeline.process_frames(test_frames)
    processing_time = (time.time() - start_time) * 1000
    
    # Display results
    print(f"⚡ Processing time: {processing_time:.2f}ms")
    print(f"📝 Generated text: {results.get('text', 'N/A')}")
    print(f"😊 Detected emotion: {results.get('metadata', {}).get('dominant_emotion', 'N/A')}")
    
    # Visualize results
    if len(test_frames) > 0:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.imshow(test_frames[0])
        plt.title("Input Frame")
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        # Display emotion probabilities
        emotions = results.get('metadata', {}).get('emotion_probabilities', {})
        if emotions:
            plt.bar(list(emotions.keys()), list(emotions.values()))
            plt.title("Emotion Probabilities")
            plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 3)
        plt.text(0.1, 0.5, f"Translation:\n{results.get('text', 'N/A')}", 
                fontsize=12, wrap=True)
        plt.title("Translation")
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    return results

# Run demo
demo_results = run_demo()
```

### 8. Performance Evaluation Cell

```python
# =============================================================================
# Performance Evaluation
# =============================================================================

from echosync.evaluate import EchoSyncEvaluator
import pandas as pd

def evaluate_pipeline():
    """Evaluate pipeline performance"""
    print("📊 Evaluating Pipeline Performance...")
    
    evaluator = EchoSyncEvaluator(config)
    
    # Run evaluation metrics
    metrics = evaluator.evaluate_full_pipeline()
    
    # Display results
    print("\n🎯 Performance Metrics:")
    print(f"Accuracy: {metrics.get('accuracy', 'N/A'):.2f}%")
    print(f"Latency: {metrics.get('latency', 'N/A'):.2f}ms")
    print(f"BLEU Score: {metrics.get('bleu_score', 'N/A'):.2f}")
    print(f"Emotion Accuracy: {metrics.get('emotion_accuracy', 'N/A'):.2f}%")
    
    # Create performance dashboard
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Latency over time
    latencies = metrics.get('latency_history', [])
    if latencies:
        axes[0, 0].plot(latencies)
        axes[0, 0].set_title("Latency Over Time")
        axes[0, 0].set_xlabel("Frame")
        axes[0, 0].set_ylabel("Latency (ms)")
    
    # Accuracy metrics
    accuracy_metrics = {
        'Gesture': metrics.get('gesture_accuracy', 0),
        'Emotion': metrics.get('emotion_accuracy', 0),
        'Translation': metrics.get('translation_accuracy', 0)
    }
    axes[0, 1].bar(accuracy_metrics.keys(), accuracy_metrics.values())
    axes[0, 1].set_title("Accuracy by Component")
    axes[0, 1].set_ylabel("Accuracy (%)")
    
    # Emotion distribution
    emotion_dist = metrics.get('emotion_distribution', {})
    if emotion_dist:
        axes[1, 0].pie(emotion_dist.values(), labels=emotion_dist.keys(), autopct='%1.1f%%')
        axes[1, 0].set_title("Emotion Distribution")
    
    # Performance summary
    summary_text = f"""
    Overall Performance:
    • Latency: {metrics.get('latency', 0):.1f}ms
    • Accuracy: {metrics.get('accuracy', 0):.1f}%
    • FPS: {1000/metrics.get('latency', 1000):.1f}
    
    Target Met: {'✅' if metrics.get('latency', 1000) < config.TARGET_LATENCY_MS else '❌'}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center')
    axes[1, 1].set_title("Performance Summary")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return metrics

# Run evaluation
evaluation_results = evaluate_pipeline()
```

### 9. Save Results Cell

```python
# =============================================================================
# Save Results to Drive
# =============================================================================

import json
import pickle
from datetime import datetime

def save_results_to_drive(results, metrics):
    """Save results to Google Drive"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(config.OUTPUT_DIR) / f"run_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    with open(save_dir / "config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2)
    
    # Save demo results
    with open(save_dir / "demo_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Save evaluation metrics
    with open(save_dir / "evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save models if they exist
    model_files = [
        "data/models/spatial_stream.pth",
        "data/models/affective_stream.pth", 
        "data/models/temporal_integration.pth",
        "data/models/nlg_model.pth"
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            shutil.copy2(model_file, save_dir / Path(model_file).name)
    
    # Save logs
    if os.path.exists("logs"):
        shutil.copytree("logs", save_dir / "logs", dirs_exist_ok=True)
    
    print(f"💾 Results saved to: {save_dir}")
    print(f"📁 Google Drive path: /content/drive/MyDrive/echosync_output/run_{timestamp}")

# Save results
save_results_to_drive(demo_results, evaluation_results)
```

### 10. Cleanup Cell

```python
# =============================================================================
# Cleanup and Summary
# =============================================================================

def cleanup():
    """Clean up temporary files and free memory"""
    
    import gc
    torch.cuda.empty_cache()
    gc.collect()
    
    print("🧹 Cleanup complete!")
    print(f"📊 GPU Memory Used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"📊 GPU Memory Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

def print_summary():
    """Print session summary"""
    print("\n" + "="*50)
    print("🎉 EcoSync Colab Session Summary")
    print("="*50)
    print(f"🔧 Device: {config.DEVICE}")
    print(f"📂 Project: {project_dir}")
    print(f"💾 Output: {config.OUTPUT_DIR}")
    print(f"⚡ Target Latency: {config.TARGET_LATENCY_MS}ms")
    print(f"🎬 Sequence Length: {config.SEQUENCE_LENGTH}")
    print(f"📊 Batch Size: {config.BATCH_SIZE}")
    
    if 'evaluation_results' in locals():
        print(f"\n📈 Performance Results:")
        print(f"   • Latency: {evaluation_results.get('latency', 'N/A'):.1f}ms")
        print(f"   • Accuracy: {evaluation_results.get('accuracy', 'N/A'):.1f}%")
        print(f"   • Target Met: {'✅' if evaluation_results.get('latency', 1000) < config.TARGET_LATENCY_MS else '❌'}")
    
    print("\n🚀 Ready for next session!")

# Run cleanup and summary
cleanup()
print_summary()
```

## Usage Instructions

### 1. Copy the Notebook
1. Open Google Colab: https://colab.research.google.com
2. Create new notebook
3. Copy and paste the cells above

### 2. Run in Order
1. **Basic Setup** - Install dependencies
2. **Project Setup** - Clone repository and setup directories
3. **Data Upload** - Upload your dataset
4. **Configuration** - Set up Colab-optimized config
5. **Preprocessing** - Process your videos
6. **Training** - Train models (optional)
7. **Demo** - Run demonstration
8. **Evaluation** - Evaluate performance
9. **Save Results** - Save to Google Drive
10. **Cleanup** - Free memory

### 3. Tips for Colab
- **GPU Usage**: Always use GPU runtime for faster processing
- **Memory Management**: Run cleanup cell between large operations
- **File Upload**: Use Google Drive for large datasets
- **Session Time**: Colab sessions timeout after 12 hours
- **Save Frequently**: Save results to Drive regularly

### 4. Data Requirements
- **Videos**: MP4 format, 30 FPS, minimum 720p
- **Storage**: Use Google Drive for datasets >1GB
- **Labels**: JSON format annotations
- **Structure**: Follow the directory structure in dataset setup guide

This complete Colab setup provides everything needed to run EcoSync in the cloud with proper data management, training, and evaluation capabilities.
