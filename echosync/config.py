import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class Config:
    """Configuration settings for EchoSync pipeline"""
    
    # Vision Layer Config
    VISION_BACKBONE: str = "resnet50"
    EMOTION_MODEL: str = "vgg16"
    HAND_LANDMARKS: int = 21
    SEQUENCE_LENGTH: int = 30
    FRAME_RATE: int = 30
    
    # NLG Layer Config
    TRANSFORMER_MODEL: str = "bert-base-uncased"
    MAX_SEQUENCE_LENGTH: int = 128
    VOCAB_SIZE: int = 30522
    HIDDEN_SIZE: int = 768
    NUM_ATTENTION_HEADS: int = 12
    NUM_LAYERS: int = 6
    
    # Synthesis Layer Config
    TTS_ENGINE: str = "pyttsx3"
    SAMPLE_RATE: int = 22050
    AUDIO_FORMAT: str = "wav"
    
    # Training Config
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    EPOCHS: int = 100
    VALIDATION_SPLIT: float = 0.2
    
    # Performance Config
    TARGET_LATENCY_MS: int = 100
    DEVICE: str = "cuda" if os.environ.get("CUDA_AVAILABLE") else "cpu"
    
    # Data Paths
    DATA_DIR: str = "data"
    MODELS_DIR: str = "data/models"
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    
    # Emotion Categories (FER dataset)
    EMOTION_CATEGORIES: List[str] = None
    
    def __post_init__(self):
        if self.EMOTION_CATEGORIES is None:
            self.EMOTION_CATEGORIES = [
                "angry", "disgust", "fear", "happy", 
                "sad", "surprise", "neutral"
            ]
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> "Config":
        """Create Config from dictionary"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict:
        """Convert Config to dictionary"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
