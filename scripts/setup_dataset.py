#!/usr/bin/env python3
"""
EcoSync Dataset Setup Script
Automated dataset preparation for EcoSync training
"""

import os
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
import pandas as pd

class DatasetSetup:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = self.data_dir / "models"
        
        # Initialize MediaPipe
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Create directories
        self._create_directories()
        
    def _create_directories(self):
        """Create necessary directory structure"""
        directories = [
            self.raw_dir / "isl_videos" / "train",
            self.raw_dir / "isl_videos" / "val", 
            self.raw_dir / "isl_videos" / "test",
            self.raw_dir / "emotion_videos" / "train",
            self.raw_dir / "emotion_videos" / "val",
            self.raw_dir / "emotion_videos" / "test",
            self.raw_dir / "annotations",
            self.processed_dir / "frames",
            self.processed_dir / "landmarks",
            self.processed_dir / "emotions",
            self.processed_dir / "sequences",
            self.models_dir,
            self.data_dir / "splits"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created directory: {directory}")
    
    def create_sample_annotations(self):
        """Create sample annotation files"""
        
        # Sample gesture annotations
        gesture_annotations = {
            "videos": [
                {
                    "video_id": "hello_001.mp4",
                    "gloss": "HELLO",
                    "meaning": "A greeting gesture",
                    "start_time": 0.5,
                    "end_time": 2.5,
                    "hand_landmarks": "will_be_extracted",
                    "emotion": "happy",
                    "confidence": 0.95,
                    "signer_id": "signer_001",
                    "recording_date": "2024-01-15"
                },
                {
                    "video_id": "thank_you_001.mp4", 
                    "gloss": "THANK_YOU",
                    "meaning": "Expression of gratitude",
                    "start_time": 0.3,
                    "end_time": 2.0,
                    "hand_landmarks": "will_be_extracted",
                    "emotion": "grateful",
                    "confidence": 0.92,
                    "signer_id": "signer_001",
                    "recording_date": "2024-01-15"
                }
            ],
            "metadata": {
                "total_videos": 2,
                "unique_glosses": 2,
                "emotions": ["happy", "grateful"],
                "created_date": "2024-01-15",
                "version": "1.0"
            }
        }
        
        # Sample emotion annotations
        emotion_annotations = {
            "videos": [
                {
                    "video_id": "happy_001.mp4",
                    "emotion": "happy",
                    "intensity": 0.8,
                    "valence": 0.9,
                    "arousal": 0.7,
                    "facial_landmarks": "will_be_extracted",
                    "confidence": 0.92,
                    "subject_id": "subject_001"
                },
                {
                    "video_id": "sad_001.mp4",
                    "emotion": "sad", 
                    "intensity": 0.6,
                    "valence": -0.7,
                    "arousal": 0.3,
                    "facial_landmarks": "will_be_extracted",
                    "confidence": 0.88,
                    "subject_id": "subject_002"
                }
            ],
            "metadata": {
                "total_videos": 2,
                "emotion_categories": ["happy", "sad"],
                "intensity_range": [0.0, 1.0],
                "created_date": "2024-01-15",
                "version": "1.0"
            }
        }
        
        # Save annotations
        with open(self.raw_dir / "annotations" / "gestures.json", "w") as f:
            json.dump(gesture_annotations, f, indent=2)
            
        with open(self.raw_dir / "annotations" / "emotions.json", "w") as f:
            json.dump(emotion_annotations, f, indent=2)
            
        print("✅ Sample annotation files created")
    
    def create_sample_videos(self, num_videos: int = 5):
        """Create sample videos for testing"""
        
        print(f"🎬 Creating {num_videos} sample videos...")
        
        # Create sample frames
        for i in range(num_videos):
            # Create a simple video with moving shapes
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(self.raw_dir / "isl_videos" / "train" / f"sample_{i:03d}.mp4"),
                fourcc, 30.0, (640, 480)
            )
            
            for frame_num in range(90):  # 3 seconds at 30fps
                # Create frame with moving circle (simulating hand movement)
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                
                # Add background
                frame[:] = (50, 50, 50)
                
                # Add moving circle (hand simulation)
                center_x = int(320 + 100 * np.sin(frame_num * 0.1))
                center_y = int(240 + 50 * np.cos(frame_num * 0.1))
                cv2.circle(frame, (center_x, center_y), 30, (0, 255, 0), -1)
                
                # Add text
                cv2.putText(frame, f"Frame {frame_num}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                out.write(frame)
            
            out.release()
        
        print(f"✅ Created {num_videos} sample ISL videos")
        
        # Create sample emotion videos
        for i in range(3):
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(self.raw_dir / "emotion_videos" / "train" / f"emotion_{i:03d}.mp4"),
                fourcc, 30.0, (640, 480)
            )
            
            for frame_num in range(60):  # 2 seconds at 30fps
                # Create face-like frame
                frame = np.ones((480, 640, 3), dtype=np.uint8) * 200
                
                # Draw face outline
                cv2.circle(frame, (320, 240), 150, (100, 100, 100), 3)
                
                # Draw eyes
                cv2.circle(frame, (280, 200), 20, (0, 0, 0), -1)
                cv2.circle(frame, (360, 200), 20, (0, 0, 0), -1)
                
                # Draw mouth (different expressions)
                if i == 0:  # Happy
                    cv2.arc(frame, (320, 280), 50, 0, 180, (0, 0, 0), 3)
                elif i == 1:  # Sad
                    cv2.arc(frame, (320, 320), 50, 180, 360, (0, 0, 0), 3)
                else:  # Neutral
                    cv2.line(frame, (270, 320), (370, 320), (0, 0, 0), 3)
                
                out.write(frame)
            
            out.release()
        
        print(f"✅ Created 3 sample emotion videos")
    
    def extract_landmarks(self):
        """Extract hand and face landmarks from videos"""
        
        print("🤚 Extracting landmarks from videos...")
        
        with self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        ) as holistic:
            
            # Process ISL videos
            isl_videos = list(self.raw_dir.glob("isl_videos/**/*.mp4"))
            
            for video_path in tqdm(isl_videos, desc="Processing ISL videos"):
                self._extract_video_landmarks(video_path, holistic, "isl")
            
            # Process emotion videos
            emotion_videos = list(self.raw_dir.glob("emotion_videos/**/*.mp4"))
            
            for video_path in tqdm(emotion_videos, desc="Processing emotion videos"):
                self._extract_video_landmarks(video_path, holistic, "emotion")
        
        print("✅ Landmark extraction complete")
    
    def _extract_video_landmarks(self, video_path: Path, holistic, video_type: str):
        """Extract landmarks from a single video"""
        
        cap = cv2.VideoCapture(str(video_path))
        
        # Create output directory
        relative_path = video_path.relative_to(self.raw_dir)
        output_dir = self.processed_dir / "landmarks" / video_type / relative_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        landmarks_data = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = holistic.process(rgb_frame)
            
            frame_landmarks = {
                "frame_number": frame_count,
                "timestamp": frame_count / 30.0,  # Assuming 30 FPS
                "hand_landmarks": [],
                "face_landmarks": [],
                "pose_landmarks": []
            }
            
            # Extract hand landmarks
            if results.left_hand_landmarks:
                frame_landmarks["hand_landmarks"].extend([
                    [lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark
                ])
            
            if results.right_hand_landmarks:
                frame_landmarks["hand_landmarks"].extend([
                    [lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark
                ])
            
            # Extract face landmarks
            if results.face_landmarks:
                frame_landmarks["face_landmarks"] = [
                    [lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark
                ]
            
            # Extract pose landmarks
            if results.pose_landmarks:
                frame_landmarks["pose_landmarks"] = [
                    [lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark
                ]
            
            landmarks_data.append(frame_landmarks)
            frame_count += 1
        
        cap.release()
        
        # Save landmarks
        output_file = output_dir / f"{video_path.stem}_landmarks.json"
        with open(output_file, "w") as f:
            json.dump(landmarks_data, f, indent=2)
    
    def create_data_splits(self, train_ratio: float = 0.7, val_ratio: float = 0.2):
        """Create train/val/test splits"""
        
        print("📊 Creating data splits...")
        
        # Get all video files
        isl_videos = list(self.raw_dir.glob("isl_videos/**/*.mp4"))
        emotion_videos = list(self.raw_dir.glob("emotion_videos/**/*.mp4"))
        
        # Shuffle and split
        np.random.shuffle(isl_videos)
        np.random.shuffle(emotion_videos)
        
        def split_videos(videos):
            n = len(videos)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))
            
            return {
                "train": [str(v.relative_to(self.raw_dir)) for v in videos[:train_end]],
                "val": [str(v.relative_to(self.raw_dir)) for v in videos[train_end:val_end]],
                "test": [str(v.relative_to(self.raw_dir)) for v in videos[val_end:]]
            }
        
        # Create splits
        isl_splits = split_videos(isl_videos)
        emotion_splits = split_videos(emotion_videos)
        
        # Save splits
        splits_data = {
            "isl_videos": isl_splits,
            "emotion_videos": emotion_splits,
            "metadata": {
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "test_ratio": 1 - train_ratio - val_ratio,
                "total_isl_videos": len(isl_videos),
                "total_emotion_videos": len(emotion_videos),
                "created_date": str(pd.Timestamp.now())
            }
        }
        
        with open(self.data_dir / "splits" / "data_splits.json", "w") as f:
            json.dump(splits_data, f, indent=2)
        
        print("✅ Data splits created")
    
    def generate_dataset_report(self):
        """Generate a comprehensive dataset report"""
        
        print("📋 Generating dataset report...")
        
        # Count files
        isl_videos = list(self.raw_dir.glob("isl_videos/**/*.mp4"))
        emotion_videos = list(self.raw_dir.glob("emotion_videos/**/*.mp4"))
        landmarks_files = list(self.processed_dir.glob("landmarks/**/*.json"))
        
        report = {
            "dataset_summary": {
                "total_isl_videos": len(isl_videos),
                "total_emotion_videos": len(emotion_videos),
                "total_landmark_files": len(landmarks_files),
                "data_directory": str(self.data_dir),
                "created_date": str(pd.Timestamp.now())
            },
            "isl_video_breakdown": {
                "train": len(list(self.raw_dir.glob("isl_videos/train/*.mp4"))),
                "val": len(list(self.raw_dir.glob("isl_videos/val/*.mp4"))),
                "test": len(list(self.raw_dir.glob("isl_videos/test/*.mp4")))
            },
            "emotion_video_breakdown": {
                "train": len(list(self.raw_dir.glob("emotion_videos/train/*.mp4"))),
                "val": len(list(self.raw_dir.glob("emotion_videos/val/*.mp4"))),
                "test": len(list(self.raw_dir.glob("emotion_videos/test/*.mp4")))
            },
            "storage_info": {
                "raw_directory_size": self._get_directory_size(self.raw_dir),
                "processed_directory_size": self._get_directory_size(self.processed_dir)
            }
        }
        
        # Save report
        with open(self.data_dir / "dataset_report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print("\n📊 Dataset Report Summary:")
        print(f"   • ISL Videos: {report['dataset_summary']['total_isl_videos']}")
        print(f"   • Emotion Videos: {report['dataset_summary']['total_emotion_videos']}")
        print(f"   • Landmark Files: {report['dataset_summary']['total_landmark_files']}")
        print(f"   • Raw Size: {report['storage_info']['raw_directory_size']:.2f} MB")
        print(f"   • Processed Size: {report['storage_info']['processed_directory_size']:.2f} MB")
        
        print("✅ Dataset report generated")
    
    def _get_directory_size(self, directory: Path) -> float:
        """Get directory size in MB"""
        total_size = 0
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        return total_size / (1024 * 1024)  # Convert to MB
    
    def setup_complete_dataset(self, create_samples: bool = True):
        """Run complete dataset setup"""
        
        print("🚀 Starting complete dataset setup...")
        
        if create_samples:
            print("\n📝 Creating sample annotations...")
            self.create_sample_annotations()
            
            print("\n🎬 Creating sample videos...")
            self.create_sample_videos(num_videos=5)
        
        print("\n🤚 Extracting landmarks...")
        self.extract_landmarks()
        
        print("\n📊 Creating data splits...")
        self.create_data_splits()
        
        print("\n📋 Generating report...")
        self.generate_dataset_report()
        
        print("\n🎉 Dataset setup complete!")
        print(f"📁 Dataset location: {self.data_dir}")
        print("✅ Ready for training!")

def main():
    parser = argparse.ArgumentParser(description="Setup EcoSync dataset")
    parser.add_argument("--data_dir", type=str, default="data", 
                       help="Data directory path")
    parser.add_argument("--create_samples", action="store_true",
                       help="Create sample videos and annotations")
    parser.add_argument("--extract_landmarks", action="store_true",
                       help="Extract landmarks from videos")
    parser.add_argument("--create_splits", action="store_true",
                       help="Create train/val/test splits")
    
    args = parser.parse_args()
    
    # Initialize dataset setup
    dataset_setup = DatasetSetup(args.data_dir)
    
    if args.create_samples:
        dataset_setup.create_sample_annotations()
        dataset_setup.create_sample_videos()
    
    if args.extract_landmarks:
        dataset_setup.extract_landmarks()
    
    if args.create_splits:
        dataset_setup.create_data_splits()
    
    # If no specific actions, run complete setup
    if not any([args.create_samples, args.extract_landmarks, args.create_splits]):
        dataset_setup.setup_complete_dataset(create_samples=True)

if __name__ == "__main__":
    main()
