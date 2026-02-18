"""
Vision Layer: Affective Stream for Emotion Detection
"""

import torch
import torch.nn as nn
import torchvision.models as models
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from ..config import Config


class AffectiveStream(nn.Module):
    """Affective Stream CNN for facial emotion detection"""
    
    def __init__(self, config: Config):
        super(AffectiveStream, self).__init__()
        self.config = config
        self.emotion_categories = config.EMOTION_CATEGORIES
        self.num_emotions = len(self.emotion_categories)
        
        # Initialize backbone (VGG-16 or Xception)
        if config.EMOTION_MODEL.lower() == "vgg16":
            self.backbone = models.vgg16(pretrained=True)
            # Modify the classifier for emotion prediction
            self.backbone.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(4096, 1024),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(1024, self.num_emotions)
            )
        elif config.EMOTION_MODEL.lower() == "xception":
            # Xception implementation (simplified)
            self.backbone = self._build_xception()
        else:
            raise ValueError(f"Unsupported emotion model: {config.EMOTION_MODEL}")
        
        # Emotion intensity regression head
        self.intensity_head = nn.Sequential(
            nn.Linear(self.num_emotions, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Arousal/Valence regression heads
        self.arousal_head = nn.Sequential(
            nn.Linear(self.num_emotions, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()  # Range [-1, 1]
        )
        
        self.valence_head = nn.Sequential(
            nn.Linear(self.num_emotions, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()  # Range [-1, 1]
        )
    
    def _build_xception(self) -> nn.Module:
        """Build simplified Xception architecture"""
        return nn.Sequential(
            # Entry flow
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # Middle flow (simplified)
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # Exit flow
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, self.num_emotions)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through affective stream
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Dict containing emotion probabilities and affective dimensions
        """
        # Get emotion probabilities
        emotion_logits = self.backbone(x)
        emotion_probs = torch.softmax(emotion_logits, dim=1)
        
        # Get emotion intensity
        intensity = self.intensity_head(emotion_probs)
        
        # Get arousal and valence
        arousal = self.arousal_head(emotion_probs)
        valence = self.valence_head(emotion_probs)
        
        return {
            "emotion_probs": emotion_probs,
            "emotion_logits": emotion_logits,
            "intensity": intensity,
            "arousal": arousal,
            "valence": valence
        }
    
    def extract_face_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract face region from image using Haar cascades
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Face region as numpy array or None if no face detected
        """
        # Load Haar cascade for face detection
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        if len(faces) > 0:
            # Use the largest face
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            
            # Extract face region with some padding
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_region = image[y1:y2, x1:x2]
            return face_region
        
        return None
    
    def preprocess_face(self, face_image: np.ndarray) -> torch.Tensor:
        """
        Preprocess face image for emotion recognition
        
        Args:
            face_image: Face region in BGR format
            
        Returns:
            Preprocessed tensor
        """
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        
        # Resize to expected input size (48x48 for FER dataset)
        face_resized = cv2.resize(face_rgb, (48, 48))
        
        # Convert to grayscale if needed (FER is typically grayscale)
        if len(face_resized.shape) == 3:
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
        else:
            face_gray = face_resized
        
        # Normalize to [0, 1]
        face_normalized = face_gray.astype(np.float32) / 255.0
        
        # Standardize
        face_standardized = (face_normalized - 0.5) / 0.5
        
        # Convert to tensor and add channel and batch dimensions
        tensor = torch.from_numpy(face_standardized).unsqueeze(0).unsqueeze(0)
        
        # Repeat channel dimension for 3-channel input if needed
        if self.config.EMOTION_MODEL.lower() == "vgg16":
            tensor = tensor.repeat(1, 3, 1, 1)
        
        return tensor
    
    def extract_emotion_vector(self, image: np.ndarray) -> Optional[Dict]:
        """
        Extract emotion vector from image
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dict containing emotion probabilities and affective dimensions
        """
        # Extract face region
        face_region = self.extract_face_region(image)
        if face_region is None:
            return None
        
        # Preprocess face
        face_tensor = self.preprocess_face(face_region)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(face_tensor)
        
        # Convert to numpy and create dictionary
        emotion_vector = {
            "emotion_probs": outputs["emotion_probs"].cpu().numpy().flatten(),
            "emotion_logits": outputs["emotion_logits"].cpu().numpy().flatten(),
            "intensity": outputs["intensity"].cpu().numpy().item(),
            "arousal": outputs["arousal"].cpu().numpy().item(),
            "valence": outputs["valence"].cpu().numpy().item(),
            "dominant_emotion": self.emotion_categories[
                np.argmax(outputs["emotion_probs"].cpu().numpy())
            ]
        }
        
        return emotion_vector
    
    def extract_emotion_sequence(self, frames: List[np.ndarray]) -> List[Dict]:
        """
        Extract emotion vectors from a sequence of frames
        
        Args:
            frames: List of video frames
            
        Returns:
            List of emotion dictionaries
        """
        sequence = []
        
        for frame in frames:
            emotion_vector = self.extract_emotion_vector(frame)
            if emotion_vector is not None:
                sequence.append(emotion_vector)
            else:
                # Pad with neutral emotion if no face detected
                neutral_vector = np.zeros(self.num_emotions)
                neutral_vector[-1] = 1.0  # Last category is typically "neutral"
                
                sequence.append({
                    "emotion_probs": neutral_vector,
                    "emotion_logits": np.zeros(self.num_emotions),
                    "intensity": 0.0,
                    "arousal": 0.0,
                    "valence": 0.0,
                    "dominant_emotion": "neutral"
                })
        
        return sequence
