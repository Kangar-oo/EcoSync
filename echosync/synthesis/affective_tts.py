"""
Synthesis Layer: Affective Text-to-Speech Engine
"""

import pyttsx3
import torch
import torchaudio
import numpy as np
import soundfile as sf
import tempfile
import os
from typing import Dict, List, Optional, Tuple, Union
from ..config import Config
from .ssml_generator import SSMLGenerator


class AffectiveTTS:
    """Affective Text-to-Speech engine with emotion modulation"""
    
    def __init__(self, config: Config):
        self.config = config
        self.sample_rate = config.SAMPLE_RATE
        self.audio_format = config.AUDIO_FORMAT
        
        # Initialize TTS engine
        self.tts_engine = pyttsx3.init()
        
        # Initialize SSML generator
        self.ssml_generator = SSMLGenerator(config)
        
        # Voice properties
        self.voices = self.tts_engine.getProperty('voices')
        self.current_voice = None
        self.default_rate = 200
        self.default_volume = 0.9
        
        # Emotion-based voice parameters
        self.emotion_voice_settings = {
            "happy": {
                "rate": 220,
                "volume": 1.0,
                "pitch": 1.2
            },
            "sad": {
                "rate": 160,
                "volume": 0.7,
                "pitch": 0.8
            },
            "angry": {
                "rate": 240,
                "volume": 1.1,
                "pitch": 1.3
            },
            "fear": {
                "rate": 230,
                "volume": 0.9,
                "pitch": 1.4
            },
            "surprise": {
                "rate": 210,
                "volume": 1.0,
                "pitch": 1.5
            },
            "disgust": {
                "rate": 180,
                "volume": 0.8,
                "pitch": 0.9
            },
            "neutral": {
                "rate": 200,
                "volume": 0.9,
                "pitch": 1.0
            }
        }
        
        # Audio processing parameters
        self.audio_effects = {
            "reverb": False,
            "echo": False,
            "noise_reduction": True,
            "normalization": True
        }
        
        # Initialize audio processing
        self._initialize_audio_processing()
    
    def _initialize_audio_processing(self):
        """Initialize audio processing components"""
        # Set default voice
        if self.voices:
            self.current_voice = self.voices[0].id
            self.tts_engine.setProperty('voice', self.current_voice)
        
        # Set default properties
        self.tts_engine.setProperty('rate', self.default_rate)
        self.tts_engine.setProperty('volume', self.default_volume)
    
    def synthesize(self, text: str, emotion_vector: np.ndarray, 
                  arousal: float = 0.0, valence: float = 0.0,
                  output_file: Optional[str] = None) -> Dict[str, Union[str, np.ndarray]]:
        """
        Synthesize speech with emotion modulation
        
        Args:
            text: Input text to synthesize
            emotion_vector: Emotion probability vector
            arousal: Arousal value (-1 to 1)
            valence: Valence value (-1 to 1)
            output_file: Optional output file path
            
        Returns:
            Dict containing audio data and metadata
        """
        # Generate SSML
        ssml = self.ssml_generator.generate_ssml(text, emotion_vector, arousal, valence)
        
        # Identify dominant emotion
        dominant_emotion = self._identify_dominant_emotion(emotion_vector)
        
        # Apply emotion-based voice settings
        self._apply_emotion_voice_settings(dominant_emotion, arousal, valence)
        
        # Generate audio
        audio_data = self._generate_audio(ssml, output_file)
        
        # Apply audio effects
        processed_audio = self._apply_audio_effects(audio_data, emotion_vector)
        
        # Create metadata
        metadata = {
            "text": text,
            "ssml": ssml,
            "dominant_emotion": dominant_emotion,
            "arousal": arousal,
            "valence": valence,
            "emotion_vector": emotion_vector.tolist(),
            "sample_rate": self.sample_rate,
            "duration": len(processed_audio) / self.sample_rate if len(processed_audio) > 0 else 0
        }
        
        return {
            "audio": processed_audio,
            "metadata": metadata,
            "ssml": ssml
        }
    
    def _identify_dominant_emotion(self, emotion_vector: np.ndarray) -> str:
        """Identify the dominant emotion from probability vector"""
        if len(emotion_vector) != len(self.config.EMOTION_CATEGORIES):
            return "neutral"
        
        dominant_idx = np.argmax(emotion_vector)
        return self.config.EMOTION_CATEGORIES[dominant_idx]
    
    def _apply_emotion_voice_settings(self, emotion: str, arousal: float, valence: float):
        """Apply emotion-based voice settings to TTS engine"""
        if emotion in self.emotion_voice_settings:
            settings = self.emotion_voice_settings[emotion]
            
            # Adjust rate based on arousal
            rate = settings["rate"]
            if arousal > 0.5:
                rate = int(rate * (1 + arousal * 0.3))
            elif arousal < -0.5:
                rate = int(rate * (1 + arousal * 0.2))
            
            # Adjust volume based on valence
            volume = settings["volume"]
            if valence > 0.3:
                volume = min(1.0, volume * (1 + valence * 0.2))
            elif valence < -0.3:
                volume = max(0.1, volume * (1 + valence * 0.1))
            
            # Apply settings
            self.tts_engine.setProperty('rate', rate)
            self.tts_engine.setProperty('volume', volume)
    
    def _generate_audio(self, ssml: str, output_file: Optional[str] = None) -> np.ndarray:
        """Generate audio from SSML using pyttsx3"""
        # Create temporary file for audio output
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Save speech to file
            self.tts_engine.save_to_file(ssml, temp_path)
            self.tts_engine.runAndWait()
            
            # Load audio data
            audio_data, sample_rate = sf.read(temp_path)
            
            # Resample if necessary
            if sample_rate != self.sample_rate:
                audio_data = self._resample_audio(audio_data, sample_rate, self.sample_rate)
            
            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Save to output file if specified
            if output_file:
                sf.write(output_file, audio_data, self.sample_rate)
            
            return audio_data
            
        except Exception as e:
            print(f"Error generating audio: {e}")
            return np.array([])
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def _resample_audio(self, audio_data: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate"""
        if original_sr == target_sr:
            return audio_data
        
        # Simple resampling using numpy (for production, use scipy.signal.resample)
        resampling_ratio = target_sr / original_sr
        new_length = int(len(audio_data) * resampling_ratio)
        
        # Use linear interpolation
        old_indices = np.arange(len(audio_data))
        new_indices = np.linspace(0, len(audio_data) - 1, new_length)
        
        resampled_audio = np.interp(new_indices, old_indices, audio_data)
        
        return resampled_audio
    
    def _apply_audio_effects(self, audio_data: np.ndarray, emotion_vector: np.ndarray) -> np.ndarray:
        """Apply audio effects based on emotion"""
        if len(audio_data) == 0:
            return audio_data
        
        processed_audio = audio_data.copy()
        
        # Apply normalization
        if self.audio_effects["normalization"]:
            processed_audio = self._normalize_audio(processed_audio)
        
        # Apply emotion-specific effects
        dominant_emotion = self._identify_dominant_emotion(emotion_vector)
        
        if dominant_emotion == "happy":
            # Add slight brightness (high frequency boost)
            processed_audio = self._apply_high_frequency_boost(processed_audio)
        elif dominant_emotion == "sad":
            # Add slight warmth (low frequency boost)
            processed_audio = self._apply_low_frequency_boost(processed_audio)
        elif dominant_emotion == "angry":
            # Add slight distortion for intensity
            processed_audio = self._apply_slight_distortion(processed_audio)
        elif dominant_emotion == "fear":
            # Add tremolo effect
            processed_audio = self._apply_tremolo(processed_audio)
        
        # Apply noise reduction
        if self.audio_effects["noise_reduction"]:
            processed_audio = self._apply_noise_reduction(processed_audio)
        
        return processed_audio
    
    def _normalize_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range"""
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            return audio_data / max_val
        return audio_data
    
    def _apply_high_frequency_boost(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply high frequency boost for brightness"""
        # Simple high-pass filter effect
        filtered_audio = audio_data.copy()
        
        # Apply simple difference filter for high frequencies
        for i in range(1, len(filtered_audio)):
            filtered_audio[i] = 0.9 * filtered_audio[i] + 0.1 * (filtered_audio[i] - filtered_audio[i-1])
        
        return filtered_audio
    
    def _apply_low_frequency_boost(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply low frequency boost for warmth"""
        # Simple low-pass filter effect
        filtered_audio = audio_data.copy()
        
        # Apply simple moving average for low frequencies
        window_size = 3
        for i in range(window_size, len(filtered_audio)):
            filtered_audio[i] = np.mean(filtered_audio[i-window_size:i+1])
        
        return filtered_audio
    
    def _apply_slight_distortion(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply slight distortion for intensity"""
        distorted_audio = audio_data.copy()
        
        # Apply soft clipping
        threshold = 0.8
        distorted_audio = np.tanh(distorted_audio / threshold) * threshold
        
        return distorted_audio
    
    def _apply_tremolo(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply tremolo effect for fear"""
        tremolo_audio = audio_data.copy()
        
        # Create tremolo envelope
        tremolo_rate = 5.0  # 5 Hz tremolo
        tremolo_depth = 0.3
        
        time = np.linspace(0, len(audio_data) / self.sample_rate, len(audio_data))
        envelope = 1.0 - tremolo_depth * (1 - np.sin(2 * np.pi * tremolo_rate * time)) / 2
        
        tremolo_audio = tremolo_audio * envelope
        
        return tremolo_audio
    
    def _apply_noise_reduction(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply simple noise reduction"""
        # Simple spectral subtraction (simplified)
        if len(audio_data) < 1024:
            return audio_data
        
        # Estimate noise from first few samples
        noise_estimate = np.std(audio_data[:256])
        
        # Apply simple threshold
        threshold = 3 * noise_estimate
        cleaned_audio = audio_data.copy()
        
        # Zero out samples below threshold (simple noise gate)
        cleaned_audio[np.abs(cleaned_audio) < threshold] *= 0.1
        
        return cleaned_audio
    
    def get_available_voices(self) -> List[Dict[str, str]]:
        """Get list of available voices"""
        voices_info = []
        
        for voice in self.voices:
            voices_info.append({
                "id": voice.id,
                "name": voice.name,
                "gender": voice.gender,
                "languages": voice.languages
            })
        
        return voices_info
    
    def set_voice(self, voice_id: str) -> bool:
        """Set the TTS voice"""
        try:
            self.tts_engine.setProperty('voice', voice_id)
            self.current_voice = voice_id
            return True
        except:
            return False
    
    def preview_emotion(self, emotion: str, text: str = "Hello, this is a test of the emotion system.") -> Dict:
        """Preview emotion with sample text"""
        # Create emotion vector
        emotion_vector = np.zeros(len(self.config.EMOTION_CATEGORIES))
        if emotion in self.config.EMOTION_CATEGORIES:
            emotion_idx = self.config.EMOTION_CATEGORIES.index(emotion)
            emotion_vector[emotion_idx] = 1.0
        
        # Set default arousal and valence for emotion
        emotion_defaults = {
            "happy": (0.7, 0.8),
            "sad": (-0.5, -0.7),
            "angry": (0.8, -0.6),
            "fear": (0.6, -0.8),
            "surprise": (0.9, 0.3),
            "disgust": (-0.3, -0.7),
            "neutral": (0.0, 0.0)
        }
        
        arousal, valence = emotion_defaults.get(emotion, (0.0, 0.0))
        
        return self.synthesize(text, emotion_vector, arousal, valence)
    
    def save_audio(self, audio_data: np.ndarray, filename: str) -> bool:
        """Save audio data to file"""
        try:
            sf.write(filename, audio_data, self.sample_rate)
            return True
        except Exception as e:
            print(f"Error saving audio: {e}")
            return False
