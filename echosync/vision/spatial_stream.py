"""
Vision Layer: Spatial Stream for Hand Tracking
"""

import torch
import torch.nn as nn
import torchvision.models as models
import mediapipe as mp
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from ..config import Config


class SpatialStream(nn.Module):
    """Spatial Stream CNN for hand tracking and landmark extraction"""
    
    def __init__(self, config: Config):
        super(SpatialStream, self).__init__()
        self.config = config
        self.hand_landmarks = config.HAND_LANDMARKS
        
        # Initialize MediaPipe Holistic for hand tracking
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ResNet-50 backbone for feature extraction
        self.backbone = models.resnet50(pretrained=True)
        self.backbone.fc = nn.Identity()  # Remove final classification layer
        
        # Custom layers for landmark prediction
        self.landmark_head = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, self.hand_landmarks * 3)  # x, y, z coordinates
        )
        
        # Confidence score for hand detection
        self.confidence_head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through spatial stream
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Dict containing landmarks and confidence scores
        """
        # Extract features using ResNet backbone
        features = self.backbone(x)
        
        # Predict hand landmarks
        landmarks = self.landmark_head(features)
        landmarks = landmarks.view(-1, self.hand_landmarks, 3)
        
        # Predict confidence
        confidence = self.confidence_head(features)
        
        return {
            "landmarks": landmarks,
            "confidence": confidence,
            "features": features
        }
    
    def extract_landmarks_mediapipe(self, image: np.ndarray) -> Optional[Dict]:
        """
        Extract hand landmarks using MediaPipe Holistic
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dict containing hand landmarks or None if no hands detected
        """
        with self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False
        ) as holistic:
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb_image)
            
            if results.left_hand_landmarks or results.right_hand_landmarks:
                landmarks = {}
                
                # Process left hand
                if results.left_hand_landmarks:
                    left_landmarks = []
                    for landmark in results.left_hand_landmarks.landmark:
                        left_landmarks.append([landmark.x, landmark.y, landmark.z])
                    landmarks["left_hand"] = np.array(left_landmarks)
                
                # Process right hand
                if results.right_hand_landmarks:
                    right_landmarks = []
                    for landmark in results.right_hand_landmarks.landmark:
                        right_landmarks.append([landmark.x, landmark.y, landmark.z])
                    landmarks["right_hand"] = np.array(right_landmarks)
                
                return landmarks
            
            return None
    
    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """
        Preprocess frame for neural network input
        
        Args:
            frame: Input frame in BGR format
            
        Returns:
            Preprocessed tensor
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to expected input size (224x224 for ResNet)
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        
        # Normalize to [0, 1]
        frame_normalized = frame_resized.astype(np.float32) / 255.0
        
        # Standardize using ImageNet mean and std
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        frame_standardized = (frame_normalized - mean) / std
        
        # Convert to tensor and add batch dimension
        tensor = torch.from_numpy(frame_standardized.transpose(2, 0, 1)).unsqueeze(0)
        
        return tensor
    
    def extract_hand_sequence(self, frames: List[np.ndarray]) -> List[Dict]:
        """
        Extract hand landmarks from a sequence of frames
        
        Args:
            frames: List of video frames
            
        Returns:
            List of landmark dictionaries
        """
        sequence = []
        
        for frame in frames:
            landmarks = self.extract_landmarks_mediapipe(frame)
            if landmarks is not None:
                sequence.append(landmarks)
            else:
                # Pad with zeros if no hands detected
                sequence.append({
                    "left_hand": np.zeros((21, 3)),
                    "right_hand": np.zeros((21, 3))
                })
        
        return sequence
