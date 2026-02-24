# EcoSync Dataset Setup Guide

## Dataset Structure

```
data/
├── raw/                          # Raw video data
│   ├── isl_videos/              # ISL gesture videos
│   │   ├── train/
│   │   │   ├── hello/
│   │   │   ├── thank_you/
│   │   │   ├── please/
│   │   │   └── ...
│   │   ├── val/
│   │   └── test/
│   ├── emotion_videos/          # Facial expression videos
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── angry/
│   │   └── ...
│   └── annotations/             # Label files
│       ├── gestures.json
│       ├── emotions.json
│       └── metadata.json
├── processed/                   # Preprocessed data
│   ├── frames/                  # Extracted frames
│   ├── landmarks/               # Hand landmarks
│   ├── emotions/               # Emotion vectors
│   └── sequences/              # Temporal sequences
├── models/                      # Trained models
│   ├── spatial_stream.pth
│   ├── affective_stream.pth
│   ├── temporal_integration.pth
│   └── nlg_model.pth
└── splits/                      # Data splits
    ├── train.json
    ├── val.json
    └── test.json
```

## Required Datasets

### 1. ISL Gesture Dataset
- **WLASL** (Word-Level American Sign Language) - Adapted for ISL
- **AUTSL** (Australian Sign Language) - For gesture recognition
- **Custom ISL Dataset** - Region-specific signs

### 2. Emotion Recognition Dataset
- **FER2013** (Facial Expression Recognition 2013)
- **AFEW** (Acted Facial Expressions in the Wild)
- **Custom Emotion Dataset** - ISL-specific expressions

### 3. Pre-trained Models
- **MediaPipe Holistic** - Hand tracking
- **ResNet-50** - Feature extraction
- **VGG-16/Xception** - Emotion recognition

## Data Collection Guidelines

### Video Requirements
- Resolution: 1280x720 minimum
- Frame Rate: 30 FPS minimum
- Format: MP4, AVI, MOV
- Duration: 2-5 seconds per gesture
- Background: Clean, non-distracting
- Lighting: Consistent, frontal lighting

### Sign Recording Guidelines
1. **Hand Position**: Center frame, clear visibility
2. **Body Position**: Upper body visible
3. **Facial Expressions**: Natural, emotion-appropriate
4. **Multiple Angles**: Front, slight side views
5. **Repetitions**: 3-5 instances per sign

### Emotion Recording Guidelines
1. **Natural Expressions**: Genuine emotional responses
2. **Intensity Levels**: Low, medium, high intensity
3. **Context**: Appropriate to sign meaning
4. **Duration**: 2-3 seconds per expression
5. **Variety**: Different people, ages, genders

## Annotation Format

### Gesture Annotations
```json
{
  "video_id": "hello_001.mp4",
  "gloss": "HELLO",
  "meaning": "A greeting",
  "start_time": 0.5,
  "end_time": 2.5,
  "hand_landmarks": [...],
  "emotion": "happy",
  "confidence": 0.95,
  "signer_id": "signer_001",
  "recording_date": "2024-01-15"
}
```

### Emotion Annotations
```json
{
  "video_id": "happy_001.mp4",
  "emotion": "happy",
  "intensity": 0.8,
  "valence": 0.9,
  "arousal": 0.7,
  "facial_landmarks": [...],
  "confidence": 0.92,
  "subject_id": "subject_001"
}
```

## Data Preprocessing Pipeline

### 1. Frame Extraction
```bash
python scripts/extract_frames.py \
    --input_dir data/raw/isl_videos \
    --output_dir data/processed/frames \
    --fps 30 \
    --resolution 1280x720
```

### 2. Landmark Extraction
```bash
python scripts/extract_landmarks.py \
    --input_dir data/processed/frames \
    --output_dir data/processed/landmarks \
    --model mediapipe
```

### 3. Emotion Processing
```bash
python scripts/process_emotions.py \
    --input_dir data/raw/emotion_videos \
    --output_dir data/processed/emotions \
    --model vgg16
```

### 4. Sequence Generation
```bash
python scripts/generate_sequences.py \
    --landmarks_dir data/processed/landmarks \
    --emotions_dir data/processed/emotions \
    --output_dir data/processed/sequences \
    --sequence_length 30
```

## Quality Control

### Validation Checks
- Video quality assessment
- Landmark extraction validation
- Emotion detection accuracy
- Annotation consistency
- Data balance verification

### Metrics to Track
- **Gesture Recognition**: >95% accuracy
- **Emotion Recognition**: >90% accuracy
- **Latency**: <100ms processing time
- **Data Balance**: Equal representation across classes

## Data Augmentation

### Video Augmentations
- Rotation: ±15 degrees
- Scaling: 0.8-1.2x
- Brightness: ±20%
- Contrast: ±15%
- Noise: Gaussian noise addition

### Landmark Augmentations
- Jittering: Small position variations
- Smoothing: Temporal filtering
- Normalization: Coordinate standardization
- Interpolation: Missing data handling

## Storage Requirements

### Estimated Storage Needs
- **Raw Videos**: ~500GB for 10,000 videos
- **Processed Frames**: ~200GB
- **Landmarks**: ~50GB
- **Models**: ~10GB
- **Total**: ~760GB

### Cloud Storage Options
- **Google Drive**: 15GB free, 100GB+ paid
- **AWS S3**: Pay-as-you-go storage
- **Google Cloud Storage**: Similar to S3
- **Azure Blob Storage**: Enterprise solutions

## Data Privacy and Ethics

### Consent Requirements
- Explicit consent from all participants
- Clear usage terms
- Right to withdraw
- Data anonymization

### Ethical Considerations
- Cultural sensitivity in sign representation
- Age-appropriate content
- Accessibility compliance
- Fair representation across demographics

## Dataset Statistics

### Target Dataset Size
- **Total Videos**: 10,000+
- **Unique Signs**: 500+
- **Emotion Categories**: 7 basic emotions
- **Signers**: 100+ diverse participants
- **Languages**: Multiple ISL dialects

### Class Distribution
- **Greetings**: 15%
- **Questions**: 20%
- **Statements**: 25%
- **Commands**: 15%
- **Emotions**: 25%

## Integration with Training Pipeline

### Data Loading
```python
from echosync.data.dataset import ISLDataset

# Load training dataset
train_dataset = ISLDataset(
    data_dir="data/processed",
    split="train",
    sequence_length=30,
    transform=True
)

# Load validation dataset
val_dataset = ISLDataset(
    data_dir="data/processed",
    split="val",
    sequence_length=30,
    transform=False
)
```

### Data Validation
```python
from echosync.data.validator import DataValidator

validator = DataValidator()
validation_results = validator.validate_dataset("data/processed")

if validation_results.is_valid:
    print("Dataset is ready for training")
else:
    print(f"Dataset issues: {validation_results.errors}")
```

## Troubleshooting

### Common Issues
1. **Insufficient Memory**: Reduce batch size, use data streaming
2. **Slow Processing**: Use GPU acceleration, parallel processing
3. **Poor Quality**: Re-record with better lighting/camera
4. **Imbalanced Data**: Use data augmentation, resampling
5. **Annotation Errors**: Manual review, automatic validation

### Performance Optimization
- Use SSD storage for faster I/O
- Implement data caching
- Use multi-threading for preprocessing
- Optimize video compression settings
