"""
Test suite for EchoSync components
"""

import unittest
import torch
import numpy as np
import cv2
from unittest.mock import Mock, patch
import tempfile
import os

from echosync import Config, EchoSyncPipeline
from echosync.vision import SpatialStream, AffectiveStream, TemporalIntegration
from echosync.nlg import TransformerNLG, GrammarMapper
from echosync.synthesis import AffectiveTTS, SSMLGenerator
from echosync.utils import (
    preprocess_video_frame,
    create_gloss_vocabulary,
    validate_emotion_vector,
    TextPostProcessor,
    AudioPostProcessor,
    EmotionPostProcessor
)


class TestConfig(unittest.TestCase):
    """Test configuration settings"""
    
    def test_config_creation(self):
        """Test config initialization"""
        config = Config()
        
        self.assertEqual(config.VISION_BACKBONE, "resnet50")
        self.assertEqual(config.EMOTION_MODEL, "vgg16")
        self.assertEqual(config.HAND_LANDMARKS, 21)
        self.assertEqual(config.SEQUENCE_LENGTH, 30)
        self.assertEqual(config.TARGET_LATENCY_MS, 100)
        self.assertEqual(len(config.EMOTION_CATEGORIES), 7)
    
    def test_config_modification(self):
        """Test config modification"""
        config = Config()
        config.LEARNING_RATE = 0.001
        config.BATCH_SIZE = 64
        
        self.assertEqual(config.LEARNING_RATE, 0.001)
        self.assertEqual(config.BATCH_SIZE, 64)
    
    def test_config_serialization(self):
        """Test config to/from dict conversion"""
        config = Config()
        config_dict = config.to_dict()
        
        self.assertIsInstance(config_dict, dict)
        self.assertIn("VISION_BACKBONE", config_dict)
        
        new_config = Config.from_dict(config_dict)
        self.assertEqual(new_config.VISION_BACKBONE, config.VISION_BACKBONE)


class TestVisionComponents(unittest.TestCase):
    """Test vision layer components"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
        self.device = torch.device("cpu")
        self.batch_size = 2
        self.seq_len = 10
        self.height, self.width = 224, 224
    
    def test_spatial_stream_initialization(self):
        """Test spatial stream initialization"""
        spatial_stream = SpatialStream(self.config)
        
        self.assertIsInstance(spatial_stream, SpatialStream)
        self.assertEqual(spatial_stream.hand_landmarks, 21)
    
    def test_spatial_stream_forward(self):
        """Test spatial stream forward pass"""
        spatial_stream = SpatialStream(self.config).to(self.device)
        
        # Create dummy input
        x = torch.randn(self.batch_size, 3, self.height, self.width).to(self.device)
        
        # Forward pass
        outputs = spatial_stream(x)
        
        self.assertIn("landmarks", outputs)
        self.assertIn("confidence", outputs)
        self.assertEqual(outputs["landmarks"].shape[0], self.batch_size)
        self.assertEqual(outputs["landmarks"].shape[1], 21)
        self.assertEqual(outputs["landmarks"].shape[2], 3)
    
    def test_affective_stream_initialization(self):
        """Test affective stream initialization"""
        affective_stream = AffectiveStream(self.config)
        
        self.assertIsInstance(affective_stream, AffectiveStream)
        self.assertEqual(len(affective_stream.emotion_categories), 7)
    
    def test_affective_stream_forward(self):
        """Test affective stream forward pass"""
        affective_stream = AffectiveStream(self.config).to(self.device)
        
        # Create dummy input
        x = torch.randn(self.batch_size, 3, 48, 48).to(self.device)
        
        # Forward pass
        outputs = affective_stream(x)
        
        self.assertIn("emotion_probs", outputs)
        self.assertIn("emotion_logits", outputs)
        self.assertIn("intensity", outputs)
        self.assertIn("arousal", outputs)
        self.assertIn("valence", outputs)
        
        # Check emotion probabilities sum to 1
        probs_sum = torch.sum(outputs["emotion_probs"], dim=1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-6))
    
    def test_temporal_integration_initialization(self):
        """Test temporal integration initialization"""
        temporal_integration = TemporalIntegration(self.config)
        
        self.assertIsInstance(temporal_integration, TemporalIntegration)
        self.assertEqual(temporal_integration.sequence_length, 30)
    
    def test_temporal_integration_forward(self):
        """Test temporal integration forward pass"""
        temporal_integration = TemporalIntegration(self.config).to(self.device)
        
        # Create dummy inputs
        hand_input_size = 21 * 3 * 2  # 21 landmarks * 3 coords * 2 hands
        emotion_input_size = len(self.config.EMOTION_CATEGORIES) + 3  # emotions + arousal + valence + intensity
        
        hand_sequence = torch.randn(self.batch_size, self.seq_len, hand_input_size).to(self.device)
        emotion_sequence = torch.randn(self.batch_size, self.seq_len, emotion_input_size).to(self.device)
        
        # Forward pass
        outputs = temporal_integration(hand_sequence, emotion_sequence)
        
        self.assertIn("gesture_logits", outputs)
        self.assertIn("gesture_probs", outputs)
        self.assertIn("fused_features", outputs)
        
        # Check gesture probabilities sum to 1
        probs_sum = torch.sum(outputs["gesture_probs"], dim=1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-6))


class TestNLGComponents(unittest.TestCase):
    """Test NLG layer components"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
        self.device = torch.device("cpu")
        self.batch_size = 2
        self.seq_len = 10
    
    def test_transformer_nlg_initialization(self):
        """Test transformer NLG initialization"""
        nlg = TransformerNLG(self.config)
        
        self.assertIsInstance(nlg, TransformerNLG)
        self.assertEqual(nlg.vocab_size, self.config.VOCAB_SIZE)
    
    def test_transformer_nlg_forward(self):
        """Test transformer NLG forward pass"""
        nlg = TransformerNLG(self.config).to(self.device)
        
        # Create dummy inputs
        gloss_sequence = torch.randint(0, 100, (self.batch_size, self.seq_len)).to(self.device)
        target_sequence = torch.randint(0, self.config.VOCAB_SIZE, (self.batch_size, self.seq_len)).to(self.device)
        emotion_vector = torch.randn(self.batch_size, len(self.config.EMOTION_CATEGORIES) + 3).to(self.device)
        
        # Forward pass
        outputs = nlg(gloss_sequence, target_sequence, emotion_vector)
        
        self.assertIn("logits", outputs)
        self.assertIn("encoder_output", outputs)
        self.assertIn("decoder_output", outputs)
        
        # Check output shapes
        self.assertEqual(outputs["logits"].shape[0], self.batch_size)
        self.assertEqual(outputs["logits"].shape[1], self.seq_len)
        self.assertEqual(outputs["logits"].shape[2], self.config.VOCAB_SIZE)
    
    def test_grammar_mapper_initialization(self):
        """Test grammar mapper initialization"""
        grammar_mapper = GrammarMapper(self.config)
        
        self.assertIsInstance(grammar_mapper, GrammarMapper)
        self.assertIn("topic_comment", grammar_mapper.sign_grammar_patterns)
        self.assertIn("declarative", grammar_mapper.spoken_grammar_patterns)
    
    def test_grammar_mapper_forward(self):
        """Test grammar mapper forward pass"""
        grammar_mapper = GrammarMapper(self.config).to(self.device)
        
        # Create dummy inputs
        encoded_sequence = torch.randn(self.batch_size, self.seq_len, self.config.HIDDEN_SIZE).to(self.device)
        emotion_vector = torch.randn(self.batch_size, len(self.config.EMOTION_CATEGORIES) + 3).to(self.device)
        
        # Forward pass
        outputs = grammar_mapper(encoded_sequence, emotion_vector)
        
        self.assertIn("pattern_logits", outputs)
        self.assertIn("pattern_probs", outputs)
        self.assertIn("reordering_weights", outputs)
        
        # Check pattern probabilities sum to 1
        probs_sum = torch.sum(outputs["pattern_probs"], dim=1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-6))


class TestSynthesisComponents(unittest.TestCase):
    """Test synthesis layer components"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
    
    def test_ssml_generator_initialization(self):
        """Test SSML generator initialization"""
        ssml_gen = SSMLGenerator(self.config)
        
        self.assertIsInstance(ssml_gen, SSMLGenerator)
        self.assertIn("happy", ssml_gen.emotion_mappings)
        self.assertIn(".", ssml_gen.punctuation_rules)
    
    def test_ssml_generator_basic(self):
        """Test basic SSML generation"""
        ssml_gen = SSMLGenerator(self.config)
        
        # Create dummy emotion vector
        emotion_vector = np.zeros(len(self.config.EMOTION_CATEGORIES))
        emotion_vector[0] = 1.0  # Set first emotion (angry) to 1.0
        
        # Generate SSML
        ssml = ssml_gen.generate_ssml("Hello world", emotion_vector)
        
        self.assertIsInstance(ssml, str)
        self.assertIn("<speak>", ssml)
        self.assertIn("Hello world", ssml)
        self.assertIn("</speak>", ssml)
    
    def test_ssml_validation(self):
        """Test SSML validation"""
        ssml_gen = SSMLGenerator(self.config)
        
        # Valid SSML
        valid_ssml = "<speak>Hello world</speak>"
        is_valid, errors = ssml_gen.validate_ssml(valid_ssml)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        
        # Invalid SSML
        invalid_ssml = "<speak>Hello world"  # Missing closing tag
        is_valid, errors = ssml_gen.validate_ssml(invalid_ssml)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
    
    @patch('echosync.synthesis.affective_tts.pyttsx3.init')
    def test_affective_tts_initialization(self, mock_init):
        """Test affective TTS initialization"""
        mock_engine = Mock()
        mock_init.return_value = mock_engine
        
        tts = AffectiveTTS(self.config)
        
        self.assertIsInstance(tts, AffectiveTTS)
        self.assertEqual(tts.sample_rate, self.config.SAMPLE_RATE)
    
    @patch('echosync.synthesis.affective_tts.pyttsx3.init')
    @patch('echosync.synthesis.affective_tts.sf.write')
    @patch('echosync.synthesis.affective_tts.sf.read')
    def test_affective_tts_synthesis(self, mock_read, mock_write, mock_init):
        """Test affective TTS synthesis"""
        # Mock pyttsx3
        mock_engine = Mock()
        mock_init.return_value = mock_engine
        
        # Mock audio file reading
        mock_read.return_value = (np.random.randn(1000), 22050)
        
        tts = AffectiveTTS(self.config)
        
        # Create dummy inputs
        text = "Hello world"
        emotion_vector = np.zeros(len(self.config.EMOTION_CATEGORIES))
        emotion_vector[0] = 1.0
        
        # Synthesize speech
        result = tts.synthesize(text, emotion_vector)
        
        self.assertIn("audio", result)
        self.assertIn("metadata", result)
        self.assertIn("ssml", result)
        self.assertIsInstance(result["audio"], np.ndarray)


class TestUtils(unittest.TestCase):
    """Test utility functions"""
    
    def test_preprocess_video_frame(self):
        """Test video frame preprocessing"""
        # Create dummy frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Preprocess
        processed = preprocess_video_frame(frame)
        
        self.assertEqual(processed.shape, (224, 224, 3))
        self.assertTrue(np.all(processed >= 0))
        self.assertTrue(np.all(processed <= 1))
    
    def test_create_gloss_vocabulary(self):
        """Test gloss vocabulary creation"""
        vocab = create_gloss_vocabulary()
        
        self.assertIsInstance(vocab, dict)
        self.assertIn("I", vocab)
        self.assertIn("GO", vocab)
        self.assertIn("HELLO", vocab)
        self.assertEqual(vocab["I"], 0)  # First item should have ID 0
    
    def test_validate_emotion_vector(self):
        """Test emotion vector validation"""
        config = Config()
        
        # Valid emotion vector
        valid_vector = np.array([0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1])
        is_valid, errors = validate_emotion_vector(valid_vector, config.EMOTION_CATEGORIES)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        
        # Invalid emotion vector (wrong length)
        invalid_vector = np.array([0.5, 0.5])
        is_valid, errors = validate_emotion_vector(invalid_vector, config.EMOTION_CATEGORIES)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        
        # Invalid emotion vector (values out of range)
        invalid_vector = np.array([1.5, -0.5, 0.2, 0.2, 0.2, 0.2, 0.2])
        is_valid, errors = validate_emotion_vector(invalid_vector, config.EMOTION_CATEGORIES)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
    
    def test_text_postprocessor(self):
        """Test text post-processing"""
        processor = TextPostProcessor()
        
        # Test cleaning
        dirty_text = "  hello   world  .  "
        clean_text = processor.clean_text(dirty_text)
        self.assertEqual(clean_text, "Hello world.")
        
        # Test fluency enhancement
        simple_text = "I go home."
        enhanced_text = processor.enhance_fluency(simple_text)
        self.assertIsInstance(enhanced_text, str)
    
    def test_audio_postprocessor(self):
        """Test audio post-processing"""
        processor = AudioPostProcessor()
        
        # Test enhancement
        audio = np.random.randn(1000)
        enhanced = processor.enhance_audio(audio)
        
        self.assertEqual(len(enhanced), len(audio))
        self.assertTrue(np.all(np.abs(enhanced) <= 1))  # Should be normalized
        
        # Test silence trimming
        audio_with_silence = np.concatenate([
            np.zeros(100),  # Silence
            np.random.randn(800),  # Audio
            np.zeros(100)   # Silence
        ])
        trimmed = processor.trim_silence(audio_with_silence, threshold=0.01)
        
        self.assertLess(len(trimmed), len(audio_with_silence))
    
    def test_emotion_postprocessor(self):
        """Test emotion post-processing"""
        processor = EmotionPostProcessor(["happy", "sad", "angry"])
        
        # Test smoothing
        emotion_sequence = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.9, 0.1, 0.0]),
            np.array([0.8, 0.2, 0.0])
        ]
        smoothed = processor.smooth_emotion_sequence(emotion_sequence)
        
        self.assertEqual(len(smoothed), len(emotion_sequence))
        for vector in smoothed:
            self.assertAlmostEqual(np.sum(vector), 1.0, places=6)
        
        # Test contrast enhancement
        emotion_vector = np.array([0.6, 0.3, 0.1])
        enhanced = processor.enhance_emotion_contrast(emotion_vector)
        
        self.assertEqual(len(enhanced), len(emotion_vector))
        self.assertAlmostEqual(np.sum(enhanced), 1.0, places=6)


class TestEchoSyncPipeline(unittest.TestCase):
    """Test main EchoSync pipeline"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
    
    @patch('echosync.vision.spatial_stream.mp.solutions.holistic.Holistic')
    @patch('echosync.vision.affective_stream.cv2.CascadeClassifier')
    def test_pipeline_initialization(self, mock_cascade, mock_holistic):
        """Test pipeline initialization"""
        # Mock MediaPipe
        mock_holistic.return_value.process.return_value = None
        
        # Mock OpenCV cascade
        mock_cascade.return_value.detectMultiFrame.return_value = []
        
        pipeline = EchoSyncPipeline(self.config)
        
        self.assertIsInstance(pipeline, EchoSyncPipeline)
        self.assertEqual(pipeline.config, self.config)
    
    @patch('echosync.vision.spatial_stream.mp.solutions.holistic.Holistic')
    @patch('echosync.vision.affective_stream.cv2.CascadeClassifier')
    def test_pipeline_frame_processing(self, mock_cascade, mock_holistic):
        """Test pipeline frame processing"""
        # Mock dependencies
        mock_holistic.return_value.process.return_value = None
        mock_cascade.return_value.detectMultiFrame.return_value = []
        
        pipeline = EchoSyncPipeline(self.config)
        
        # Create dummy frames
        frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(10)]
        
        # Process frames
        results = pipeline.process_frames(frames)
        
        # Check results structure
        self.assertIsInstance(results, dict)
        # Note: With mocked dependencies, we expect some error or minimal results


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_end_to_end_workflow(self):
        """Test end-to-end workflow with mocked dependencies"""
        # This test would verify the complete workflow
        # In practice, this would require real test data and models
        
        config = Config()
        
        # Test that all components can be initialized together
        try:
            spatial_stream = SpatialStream(config)
            affective_stream = AffectiveStream(config)
            temporal_integration = TemporalIntegration(config)
            transformer_nlg = TransformerNLG(config)
            grammar_mapper = GrammarMapper(config)
            ssml_generator = SSMLGenerator(config)
            
            # If we get here, all components initialized successfully
            self.assertTrue(True)
            
        except Exception as e:
            self.fail(f"Component initialization failed: {str(e)}")
    
    def test_config_consistency(self):
        """Test configuration consistency across components"""
        config = Config()
        
        # Check that emotion categories are consistent
        self.assertEqual(len(config.EMOTION_CATEGORIES), 7)
        
        # Check that sequence length is reasonable
        self.assertGreater(config.SEQUENCE_LENGTH, 0)
        self.assertLess(config.SEQUENCE_LENGTH, 1000)
        
        # Check that target latency is reasonable
        self.assertGreater(config.TARGET_LATENCY_MS, 0)
        self.assertLess(config.TARGET_LATENCY_MS, 1000)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
