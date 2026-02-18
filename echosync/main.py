"""
EchoSync Main Pipeline
"""

import cv2
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Union
import time
from collections import deque

from .config import Config
from .vision import SpatialStream, AffectiveStream, TemporalIntegration
from .nlg import TransformerNLG, GrammarMapper
from .synthesis import AffectiveTTS, SSMLGenerator
from .utils import (
    preprocess_video_frame,
    extract_frames_from_video,
    smooth_landmark_sequence,
    normalize_landmarks,
    create_gloss_vocabulary,
    measure_latency,
    TextPostProcessor,
    AudioPostProcessor,
    EmotionPostProcessor
)


class EchoSyncPipeline:
    """Main EchoSync pipeline for ISL to speech translation"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        
        # Initialize components
        self._initialize_components()
        
        # Initialize post-processors
        self.text_postprocessor = TextPostProcessor()
        self.audio_postprocessor = AudioPostProcessor(self.config.SAMPLE_RATE)
        self.emotion_postprocessor = EmotionPostProcessor(self.config.EMOTION_CATEGORIES)
        
        # Gloss vocabulary
        self.gloss_vocab = create_gloss_vocabulary()
        self.reverse_gloss_vocab = {v: k for k, v in self.gloss_vocab.items()}
        
        # Performance tracking
        self.latency_history = deque(maxlen=100)
        self.processing_times = {}
        
        # State management
        self.current_emotion_context = np.zeros(len(self.config.EMOTION_CATEGORIES))
        self.gesture_buffer = deque(maxlen=self.config.SEQUENCE_LENGTH)
        self.emotion_buffer = deque(maxlen=self.config.SEQUENCE_LENGTH)
    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        device = torch.device(self.config.DEVICE)
        
        # Vision components
        self.spatial_stream = SpatialStream(self.config).to(device)
        self.affective_stream = AffectiveStream(self.config).to(device)
        self.temporal_integration = TemporalIntegration(self.config).to(device)
        
        # NLG components
        self.transformer_nlg = TransformerNLG(self.config).to(device)
        self.grammar_mapper = GrammarMapper(self.config).to(device)
        
        # Synthesis components
        self.affective_tts = AffectiveTTS(self.config)
        self.ssml_generator = SSMLGenerator(self.config)
        
        print(f"EchoSync pipeline initialized on device: {device}")
    
    def process_video_stream(self, video_source: Union[str, int, cv2.VideoCapture], 
                           max_frames: int = 30) -> Dict[str, any]:
        """
        Process video stream and generate speech
        
        Args:
            video_source: Video file path, camera index, or VideoCapture object
            max_frames: Maximum number of frames to process
            
        Returns:
            Dictionary containing results and metadata
        """
        start_time = time.time()
        
        # Extract frames
        frames = self._extract_frames(video_source, max_frames)
        
        if not frames:
            return {"error": "No frames extracted from video source"}
        
        # Process frames through pipeline
        results = self.process_frames(frames)
        
        # Calculate total latency
        total_latency = (time.time() - start_time) * 1000
        self.latency_history.append(total_latency)
        
        results["metadata"]["total_latency_ms"] = total_latency
        results["metadata"]["frames_processed"] = len(frames)
        
        return results
    
    def process_frames(self, frames: List[np.ndarray]) -> Dict[str, any]:
        """
        Process list of frames through complete pipeline
        
        Args:
            frames: List of video frames
            
        Returns:
            Dictionary containing pipeline results
        """
        # Step 1: Vision processing
        vision_results = self._process_vision(frames)
        
        if "error" in vision_results:
            return {"error": vision_results["error"]}
        
        # Step 2: NLG processing
        nlg_results = self._process_nlg(vision_results)
        
        if "error" in nlg_results:
            return {"error": nlg_results["error"]}
        
        # Step 3: Synthesis processing
        synthesis_results = self._process_synthesis(nlg_results)
        
        if "error" in synthesis_results:
            return {"error": synthesis_results["error"]}
        
        # Step 4: Post-processing
        final_results = self._post_process_results(nlg_results, synthesis_results)
        
        return final_results
    
    def _extract_frames(self, video_source: Union[str, int, cv2.VideoCapture], 
                       max_frames: int) -> List[np.ndarray]:
        """Extract frames from video source"""
        if isinstance(video_source, (str, int)):
            cap = cv2.VideoCapture(video_source)
            if not cap.isOpened():
                return []
        else:
            cap = video_source
        
        frames = []
        try:
            while len(frames) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
        finally:
            if isinstance(video_source, (str, int)):
                cap.release()
        
        return frames
    
    def _process_vision(self, frames: List[np.ndarray]) -> Dict[str, any]:
        """Process frames through vision pipeline"""
        try:
            # Extract hand landmarks
            hand_sequence = self.spatial_stream.extract_hand_sequence(frames)
            
            # Extract emotion vectors
            emotion_sequence = self.affective_stream.extract_emotion_sequence(frames)
            
            # Smooth sequences
            if hand_sequence:
                smoothed_hand = smooth_landmark_sequence(hand_sequence)
            else:
                smoothed_hand = []
            
            if emotion_sequence:
                smoothed_emotion = self.emotion_postprocessor.smooth_emotion_sequence(emotion_sequence)
            else:
                smoothed_emotion = []
            
            # Temporal integration
            if smoothed_hand and smoothed_emotion:
                gloss_sequence = self.temporal_integration.extract_gloss_sequence(
                    smoothed_hand, smoothed_emotion
                )
            else:
                gloss_sequence = {"gesture_probs": np.zeros(100), "predicted_gloss": 0}
            
            return {
                "hand_sequence": smoothed_hand,
                "emotion_sequence": smoothed_emotion,
                "gloss_sequence": gloss_sequence,
                "frames": frames
            }
            
        except Exception as e:
            return {"error": f"Vision processing failed: {str(e)}"}
    
    def _process_nlg(self, vision_results: Dict[str, any]) -> Dict[str, any]:
        """Process vision results through NLG pipeline"""
        try:
            # Get gloss and emotion data
            gloss_data = vision_results["gloss_sequence"]
            emotion_sequence = vision_results["emotion_sequence"]
            
            # Convert gloss to text
            if emotion_sequence:
                # Use average emotion from sequence
                avg_emotion = np.mean([e["emotion_probs"] for e in emotion_sequence], axis=0)
            else:
                avg_emotion = np.zeros(len(self.config.EMOTION_CATEGORIES))
            
            # Generate text from gloss
            gloss_id = gloss_data["predicted_gloss"]
            gloss_text = self.reverse_gloss_vocab.get(gloss_id, "UNKNOWN")
            
            # Simple text generation (in practice, would use transformer)
            generated_text = self._generate_text_from_gloss(gloss_text, avg_emotion)
            
            # Apply grammar mapping
            if hasattr(self.grammar_mapper, 'map_grammar'):
                grammar_result = self.grammar_mapper.map_grammar(
                    [gloss_text], avg_emotion, gloss_data.get("fused_features", np.zeros(256))
                )
                enhanced_text = grammar_result.get("enhanced_sequence", generated_text)
            else:
                enhanced_text = generated_text
            
            # Post-process text
            final_text = self.text_postprocessor.clean_text(enhanced_text)
            final_text = self.text_postprocessor.enhance_fluency(final_text)
            
            return {
                "gloss_text": gloss_text,
                "generated_text": generated_text,
                "enhanced_text": enhanced_text,
                "final_text": final_text,
                "emotion_vector": avg_emotion,
                "grammar_result": grammar_result if 'grammar_result' in locals() else {}
            }
            
        except Exception as e:
            return {"error": f"NLG processing failed: {str(e)}"}
    
    def _process_synthesis(self, nlg_results: Dict[str, any]) -> Dict[str, any]:
        """Process NLG results through synthesis pipeline"""
        try:
            text = nlg_results["final_text"]
            emotion_vector = nlg_results["emotion_vector"]
            
            # Extract arousal and valence
            if len(emotion_vector) >= 2:
                arousal = emotion_vector[-2] if len(emotion_vector) > 2 else 0.0
                valence = emotion_vector[-1] if len(emotion_vector) > 2 else 0.0
            else:
                arousal = 0.0
                valence = 0.0
            
            # Generate speech
            synthesis_result = self.affective_tts.synthesize(
                text, emotion_vector, arousal, valence
            )
            
            # Post-process audio
            enhanced_audio = self.audio_postprocessor.enhance_audio(synthesis_result["audio"])
            trimmed_audio = self.audio_postprocessor.trim_silence(enhanced_audio)
            
            synthesis_result["enhanced_audio"] = enhanced_audio
            synthesis_result["trimmed_audio"] = trimmed_audio
            
            return synthesis_result
            
        except Exception as e:
            return {"error": f"Synthesis processing failed: {str(e)}"}
    
    def _post_process_results(self, nlg_results: Dict[str, any], 
                            synthesis_results: Dict[str, any]) -> Dict[str, any]:
        """Post-process and combine all results"""
        # Create comprehensive result dictionary
        final_results = {
            "text": nlg_results["final_text"],
            "audio": synthesis_results.get("trimmed_audio", synthesis_results.get("audio", np.array([]))),
            "ssml": synthesis_results.get("ssml", ""),
            "metadata": {
                "gloss": nlg_results["gloss_text"],
                "emotion_vector": nlg_results["emotion_vector"].tolist(),
                "dominant_emotion": self.config.EMOTION_CATEGORIES[
                    np.argmax(nlg_results["emotion_vector"])
                ],
                "sample_rate": self.config.SAMPLE_RATE,
                "audio_duration": len(synthesis_results.get("audio", [])) / self.config.SAMPLE_RATE,
                "processing_times": self.processing_times,
                "average_latency_ms": np.mean(self.latency_history) if self.latency_history else 0
            },
            "intermediate_results": {
                "vision": {
                    "hand_sequence_detected": len(nlg_results.get("hand_sequence", [])) > 0,
                    "emotion_sequence_detected": len(nlg_results.get("emotion_sequence", [])) > 0
                },
                "nlg": {
                    "grammar_mapping_applied": len(nlg_results.get("grammar_result", {})) > 0,
                    "text_post_processed": True
                },
                "synthesis": {
                    "ssml_generated": len(synthesis_results.get("ssml", "")) > 0,
                    "audio_enhanced": "enhanced_audio" in synthesis_results
                }
            }
        }
        
        return final_results
    
    def _generate_text_from_gloss(self, gloss: str, emotion_vector: np.ndarray) -> str:
        """Generate text from gloss (simplified implementation)"""
        # Simple gloss-to-text mapping
        gloss_mappings = {
            "GO": "I want to go",
            "EAT": "I want to eat",
            "DRINK": "I want to drink", 
            "SLEEP": "I want to sleep",
            "WORK": "I need to work",
            "PLAY": "I want to play",
            "LOVE": "I love you",
            "LIKE": "I like this",
            "WANT": "I want this",
            "NEED": "I need this",
            "HELLO": "Hello",
            "THANK": "Thank you",
            "PLEASE": "Please",
            "SORRY": "I am sorry",
            "YES": "Yes",
            "NO": "No"
        }
        
        # Get base text
        base_text = gloss_mappings.get(gloss, f"I am {gloss.lower()}")
        
        # Modify based on emotion
        dominant_emotion = self.config.EMOTION_CATEGORIES[np.argmax(emotion_vector)]
        
        emotion_modifiers = {
            "happy": " happily",
            "sad": " sadly",
            "angry": " angrily",
            "excited": " excitedly",
            "fearful": " fearfully",
            "surprised": " surprisingly",
            "disgusted": " disgustedly"
        }
        
        if dominant_emotion in emotion_modifiers:
            # Add emotion modifier
            words = base_text.split()
            if len(words) >= 2:
                base_text = " ".join(words[:-1]) + emotion_modifiers[dominant_emotion] + " " + words[-1]
        
        return base_text
    
    def process_real_time(self, frame: np.ndarray) -> Dict[str, any]:
        """Process single frame for real-time applications"""
        start_time = time.time()
        
        # Add frame to buffer
        self.gesture_buffer.append(frame)
        
        # Process if buffer is full
        if len(self.gesture_buffer) == self.config.SEQUENCE_LENGTH:
            frames = list(self.gesture_buffer)
            results = self.process_frames(frames)
            
            # Update emotion context
            if "emotion_vector" in results.get("metadata", {}):
                self.current_emotion_context = np.array(results["metadata"]["emotion_vector"])
            
            # Calculate latency
            latency = (time.time() - start_time) * 1000
            results["metadata"]["real_time_latency_ms"] = latency
            
            return results
        
        return {"status": "buffering", "frames_in_buffer": len(self.gesture_buffer)}
    
    def save_results(self, results: Dict[str, any], output_dir: str = "output"):
        """Save pipeline results to files"""
        import os
        import json
        import soundfile as sf
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save text
        if "text" in results:
            with open(os.path.join(output_dir, "output.txt"), "w") as f:
                f.write(results["text"])
        
        # Save audio
        if "audio" in results and len(results["audio"]) > 0:
            sf.write(
                os.path.join(output_dir, "output.wav"),
                results["audio"],
                self.config.SAMPLE_RATE
            )
        
        # Save SSML
        if "ssml" in results and results["ssml"]:
            with open(os.path.join(output_dir, "output.ssml"), "w") as f:
                f.write(results["ssml"])
        
        # Save metadata
        if "metadata" in results:
            with open(os.path.join(output_dir, "metadata.json"), "w") as f:
                json.dump(results["metadata"], f, indent=2)
        
        print(f"Results saved to {output_dir}")
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics"""
        if not self.latency_history:
            return {"average_latency_ms": 0, "max_latency_ms": 0, "min_latency_ms": 0}
        
        return {
            "average_latency_ms": np.mean(self.latency_history),
            "max_latency_ms": np.max(self.latency_history),
            "min_latency_ms": np.min(self.latency_history),
            "std_latency_ms": np.std(self.latency_history),
            "target_latency_ms": self.config.TARGET_LATENCY_MS,
            "performance_ratio": np.mean(self.latency_history) / self.config.TARGET_LATENCY_MS
        }
    
    def reset_state(self):
        """Reset pipeline state"""
        self.gesture_buffer.clear()
        self.emotion_buffer.clear()
        self.current_emotion_context = np.zeros(len(self.config.EMOTION_CATEGORIES))
        self.latency_history.clear()
        self.processing_times.clear()
    
    def set_emotion_context(self, emotion_vector: np.ndarray):
        """Manually set emotion context"""
        if len(emotion_vector) == len(self.config.EMOTION_CATEGORIES):
            self.current_emotion_context = emotion_vector
    
    def preview_emotion(self, emotion: str, text: str = "Hello, this is a test.") -> Dict[str, any]:
        """Preview emotion synthesis"""
        return self.affective_tts.preview_emotion(emotion, text)
