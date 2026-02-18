"""
Utility functions for EchoSync pipeline
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import torch


def preprocess_video_frame(frame: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocess video frame for neural network input
    
    Args:
        frame: Input frame in BGR format
        target_size: Target size for resizing
        
    Returns:
        Preprocessed frame
    """
    # Resize frame
    resized = cv2.resize(frame, target_size)
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    normalized = rgb.astype(np.float32) / 255.0
    
    return normalized


def extract_frames_from_video(video_path: str, max_frames: int = 30) -> List[np.ndarray]:
    """
    Extract frames from video file
    
    Args:
        video_path: Path to video file
        max_frames: Maximum number of frames to extract
        
    Returns:
        List of video frames
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frames.append(frame)
            
            if len(frames) >= max_frames:
                break
    finally:
        cap.release()
    
    return frames


def smooth_landmark_sequence(landmarks: List[np.ndarray], window_size: int = 5) -> List[np.ndarray]:
    """
    Apply temporal smoothing to landmark sequence
    
    Args:
        landmarks: List of landmark arrays
        window_size: Size of smoothing window
        
    Returns:
        Smoothed landmark sequence
    """
    if len(landmarks) < window_size:
        return landmarks
    
    smoothed = []
    for i in range(len(landmarks)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(landmarks), i + window_size // 2 + 1)
        
        window = landmarks[start_idx:end_idx]
        smoothed_landmark = np.mean(window, axis=0)
        smoothed.append(smoothed_landmark)
    
    return smoothed


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalize landmarks to be scale and translation invariant
    
    Args:
        landmarks: Landmark array of shape (N, 3)
        
    Returns:
        Normalized landmarks
    """
    if len(landmarks) == 0:
        return landmarks
    
    # Center at origin
    centroid = np.mean(landmarks[:, :2], axis=0)
    centered = landmarks.copy()
    centered[:, :2] -= centroid
    
    # Scale to unit size
    max_dist = np.max(np.linalg.norm(centered[:, :2], axis=1))
    if max_dist > 0:
        centered[:, :2] /= max_dist
    
    return centered


def detect_gesture_boundaries(landmark_sequence: List[np.ndarray], 
                             threshold: float = 0.1) -> List[int]:
    """
    Detect gesture boundaries in landmark sequence
    
    Args:
        landmark_sequence: Sequence of landmark arrays
        threshold: Threshold for boundary detection
        
    Returns:
        List of boundary indices
    """
    if len(landmark_sequence) < 2:
        return [0]
    
    boundaries = [0]
    
    for i in range(1, len(landmark_sequence)):
        # Calculate velocity between consecutive frames
        velocity = np.linalg.norm(landmark_sequence[i] - landmark_sequence[i-1])
        
        # Check for significant movement (potential gesture start)
        if velocity > threshold:
            boundaries.append(i)
    
    return boundaries


def interpolate_missing_landmarks(landmarks: List[np.ndarray]) -> List[np.ndarray]:
    """
    Interpolate missing or invalid landmarks
    
    Args:
        landmarks: List of landmark arrays (may contain zeros)
        
    Returns:
        Interpolated landmark sequence
    """
    if not landmarks:
        return landmarks
    
    interpolated = []
    
    for i, landmark in enumerate(landmarks):
        if np.allclose(landmark, 0):  # Missing landmark
            # Find previous and next valid landmarks
            prev_valid = None
            next_valid = None
            
            # Search backwards
            for j in range(i-1, -1, -1):
                if not np.allclose(landmarks[j], 0):
                    prev_valid = landmarks[j]
                    break
            
            # Search forwards
            for j in range(i+1, len(landmarks)):
                if not np.allclose(landmarks[j], 0):
                    next_valid = landmarks[j]
                    break
            
            # Interpolate
            if prev_valid is not None and next_valid is not None:
                # Linear interpolation
                t = i / (len(landmarks) - 1)
                interpolated_landmark = prev_valid * (1 - t) + next_valid * t
                interpolated.append(interpolated_landmark)
            elif prev_valid is not None:
                # Use previous valid landmark
                interpolated.append(prev_valid)
            elif next_valid is not None:
                # Use next valid landmark
                interpolated.append(next_valid)
            else:
                # Use zeros if no valid landmarks found
                interpolated.append(np.zeros_like(landmark))
        else:
            interpolated.append(landmark)
    
    return interpolated


def calculate_emotion_intensity(emotion_vector: np.ndarray) -> float:
    """
    Calculate overall emotion intensity from emotion vector
    
    Args:
        emotion_vector: Emotion probability vector
        
    Returns:
        Emotion intensity score
    """
    if len(emotion_vector) == 0:
        return 0.0
    
    # Remove neutral emotion if present
    if len(emotion_vector) > 1:
        non_neutral = emotion_vector[:-1]  # Assume last is neutral
        return np.max(non_neutral)
    else:
        return emotion_vector[0]


def blend_emotion_vectors(emotion_vectors: List[np.ndarray], 
                         weights: Optional[List[float]] = None) -> np.ndarray:
    """
    Blend multiple emotion vectors
    
    Args:
        emotion_vectors: List of emotion vectors
        weights: Optional weights for blending
        
    Returns:
        Blended emotion vector
    """
    if not emotion_vectors:
        return np.array([])
    
    if weights is None:
        weights = np.ones(len(emotion_vectors)) / len(emotion_vectors)
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / np.sum(weights)
    
    # Weighted average
    blended = np.zeros_like(emotion_vectors[0])
    for vector, weight in zip(emotion_vectors, weights):
        blended += vector * weight
    
    return blended


def postprocess_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Post-process audio for better quality
    
    Args:
        audio: Audio signal
        sample_rate: Sample rate
        
    Returns:
        Processed audio
    """
    if len(audio) == 0:
        return audio
    
    # Normalize audio
    audio = audio / np.max(np.abs(audio))
    
    # Apply fade in/out
    fade_samples = int(0.1 * sample_rate)  # 100ms fade
    
    # Fade in
    if len(audio) > fade_samples:
        fade_in = np.linspace(0, 1, fade_samples)
        audio[:fade_samples] *= fade_in
    
    # Fade out
    if len(audio) > fade_samples:
        fade_out = np.linspace(1, 0, fade_samples)
        audio[-fade_samples:] *= fade_out
    
    return audio


def create_gloss_vocabulary() -> Dict[str, int]:
    """
    Create gloss vocabulary mapping
    
    Returns:
        Dictionary mapping gloss names to IDs
    """
    # Basic ISL glosses (expanded set)
    glosses = [
        # Pronouns
        "I", "YOU", "HE", "SHE", "WE", "THEY",
        
        # Common verbs
        "GO", "COME", "EAT", "DRINK", "SLEEP", "WORK", "PLAY", "STUDY",
        "WANT", "NEED", "LIKE", "LOVE", "HATE", "KNOW", "THINK",
        
        # Common nouns
        "HOUSE", "SCHOOL", "MARKET", "HOSPITAL", "CAR", "BUS", "FOOD",
        "WATER", "BOOK", "PEN", "PHONE", "COMPUTER", "FRIEND", "FAMILY",
        
        # Adjectives
        "GOOD", "BAD", "BIG", "SMALL", "HOT", "COLD", "HAPPY", "SAD",
        "ANGRY", "TIRED", "BUSY", "FREE", "NEW", "OLD", "YOUNG",
        
        # Time
        "NOW", "TODAY", "YESTERDAY", "TOMORROW", "WEEK", "MONTH", "YEAR",
        "MORNING", "AFTERNOON", "EVENING", "NIGHT",
        
        # Questions
        "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH",
        
        # Connectives
        "AND", "OR", "BUT", "BECAUSE", "IF", "WHEN", "THEN",
        
        # Quantifiers
        "ONE", "TWO", "THREE", "FOUR", "FIVE", "MANY", "FEW", "ALL", "NONE",
        
        # Modifiers
        "VERY", "MORE", "LESS", "AGAIN", "NOT", "NEVER", "ALWAYS",
        
        # ISL specific
        "PLEASE", "THANK", "SORRY", "HELLO", "GOODBYE", "YES", "NO"
    ]
    
    return {gloss: i for i, gloss in enumerate(glosses)}


def validate_emotion_vector(emotion_vector: np.ndarray, 
                          expected_categories: List[str]) -> Tuple[bool, List[str]]:
    """
    Validate emotion vector format and values
    
    Args:
        emotion_vector: Emotion vector to validate
        expected_categories: Expected emotion categories
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check length
    if len(emotion_vector) != len(expected_categories):
        errors.append(f"Expected {len(expected_categories)} emotions, got {len(emotion_vector)}")
    
    # Check values are between 0 and 1
    if np.any(emotion_vector < 0) or np.any(emotion_vector > 1):
        errors.append("Emotion values must be between 0 and 1")
    
    # Check if sum is approximately 1 (probability distribution)
    if not np.isclose(np.sum(emotion_vector), 1.0, atol=0.1):
        errors.append("Emotion vector should sum to approximately 1")
    
    return len(errors) == 0, errors


def create_batch_sequences(sequences: List[List], batch_size: int = 32) -> List[List]:
    """
    Create batches from sequences for efficient processing
    
    Args:
        sequences: List of sequences
        batch_size: Batch size
        
    Returns:
        List of batches
    """
    batches = []
    
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]
        batches.append(batch)
    
    return batches


def measure_latency(func, *args, **kwargs) -> Tuple[float, any]:
    """
    Measure function execution latency
    
    Args:
        func: Function to measure
        *args: Function arguments
        **kwargs: Function keyword arguments
        
    Returns:
        Tuple of (latency_ms, result)
    """
    import time
    
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    
    latency_ms = (end_time - start_time) * 1000
    
    return latency_ms, result
