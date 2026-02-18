"""
Demo script for EchoSync ISL to Speech Translation

"""

import cv2
import numpy as np
import argparse
import os
from echosync import EchoSyncPipeline, Config


def demo_webcam():
    """Demo with webcam input"""
    print("Starting EchoSync webcam demo...")
    print("Press 'q' to quit, 's' to save current frame")
    
    # Initialize pipeline
    config = Config()
    pipeline = EchoSyncPipeline(config)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam opened. Position yourself in front of camera and start signing!")
    
    frame_count = 0
    sequence_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Display frame
        cv2.imshow("EchoSync - ISL to Speech", frame)
        
        # Collect frames for processing
        sequence_frames.append(frame.copy())
        frame_count += 1
        
        # Process every 30 frames
        if frame_count % 30 == 0 and len(sequence_frames) >= 30:
            print(f"Processing frames {frame_count-29} to {frame_count}...")
            
            # Process frames
            results = pipeline.process_frames(sequence_frames[-30:])
            
            if "error" not in results:
                print(f"Detected: {results['metadata']['gloss']}")
                print(f"Generated text: {results['text']}")
                print(f"Dominant emotion: {results['metadata']['dominant_emotion']}")
                
                # Save results
                pipeline.save_results(results, f"output/webcam_demo_{frame_count}")
                
                # Play audio if available
                if "audio" in results and len(results["audio"]) > 0:
                    try:
                        import sounddevice as sd
                        sd.play(results["audio"], config.SAMPLE_RATE)
                    except ImportError:
                        print("Install sounddevice to play audio: pip install sounddevice")
            else:
                print(f"Processing error: {results['error']}")
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            cv2.imwrite(f"output/frame_{frame_count}.jpg", frame)
            print(f"Frame saved as frame_{frame_count}.jpg")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam demo ended")


def demo_video_file(video_path: str):
    """Demo with video file input"""
    print(f"Processing video file: {video_path}")
    
    # Initialize pipeline
    config = Config()
    pipeline = EchoSyncPipeline(config)
    
    # Process video
    results = pipeline.process_video_stream(video_path, max_frames=60)
    
    if "error" not in results:
        print("Processing completed successfully!")
        print(f"Detected gloss: {results['metadata']['gloss']}")
        print(f"Generated text: {results['text']}")
        print(f"Dominant emotion: {results['metadata']['dominant_emotion']}")
        print(f"Processing latency: {results['metadata']['total_latency_ms']:.2f} ms")
        print(f"Audio duration: {results['metadata']['audio_duration']:.2f} seconds")
        
        # Save results
        output_dir = f"output/video_demo_{os.path.basename(video_path).split('.')[0]}"
        pipeline.save_results(results, output_dir)
        
        # Play audio if available
        if "audio" in results and len(results["audio"]) > 0:
            try:
                import sounddevice as sd
                print("Playing generated audio...")
                sd.play(results["audio"], config.SAMPLE_RATE)
                sd.wait()  # Wait for audio to finish
            except ImportError:
                print("Install sounddevice to play audio: pip install sounddevice")
    else:
        print(f"Processing error: {results['error']}")


def demo_emotion_preview():
    """Demo emotion synthesis preview"""
    print("Testing emotion synthesis...")
    
    # Initialize pipeline
    config = Config()
    pipeline = EchoSyncPipeline(config)
    
    # Test each emotion
    emotions = config.EMOTION_CATEGORIES
    test_text = "Hello, this is EchoSync speaking with different emotions."
    
    for emotion in emotions:
        print(f"Testing {emotion} emotion...")
        
        try:
            result = pipeline.preview_emotion(emotion, test_text)
            
            if "audio" in result and len(result["audio"]) > 0:
                print(f"Generated {emotion} speech successfully")
                
                # Save audio
                output_path = f"output/emotion_demo_{emotion}.wav"
                pipeline.affective_tts.save_audio(result["audio"], output_path)
                print(f"Saved to {output_path}")
                
                # Play audio
                try:
                    import sounddevice as sd
                    sd.play(result["audio"], config.SAMPLE_RATE)
                    sd.wait()
                except ImportError:
                    print("Install sounddevice to play audio: pip install sounddevice")
            else:
                print(f"Failed to generate {emotion} speech")
                
        except Exception as e:
            print(f"Error with {emotion}: {str(e)}")


def demo_performance_test():
    """Demo performance testing"""
    print("Running performance test...")
    
    config = Config()
    pipeline = EchoSyncPipeline(config)
    
    # Generate test frames
    test_frames = []
    for i in range(30):
        # Create random test frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        test_frames.append(frame)
    
    # Run multiple iterations
    latencies = []
    num_iterations = 10
    
    for i in range(num_iterations):
        print(f"Iteration {i+1}/{num_iterations}")
        
        start_time = np.time.time()
        results = pipeline.process_frames(test_frames)
        end_time = np.time.time()
        
        latency = (end_time - start_time) * 1000
        latencies.append(latency)
        
        if "error" not in results:
            print(f"  Latency: {latency:.2f} ms")
            print(f"  Generated: {results['text']}")
        else:
            print(f"  Error: {results['error']}")
    
    # Calculate statistics
    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    min_latency = np.min(latencies)
    max_latency = np.max(latencies)
    
    print("\nPerformance Results:")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"Std deviation: {std_latency:.2f} ms")
    print(f"Min latency: {min_latency:.2f} ms")
    print(f"Max latency: {max_latency:.2f} ms")
    print(f"Target latency: {config.TARGET_LATENCY_MS} ms")
    print(f"Performance ratio: {avg_latency / config.TARGET_LATENCY_MS:.2f}")
    
    # Save performance report
    with open("output/performance_report.txt", "w") as f:
        f.write("EchoSync Performance Report\n")
        f.write("=" * 30 + "\n")
        f.write(f"Iterations: {num_iterations}\n")
        f.write(f"Average latency: {avg_latency:.2f} ms\n")
        f.write(f"Std deviation: {std_latency:.2f} ms\n")
        f.write(f"Min latency: {min_latency:.2f} ms\n")
        f.write(f"Max latency: {max_latency:.2f} ms\n")
        f.write(f"Target latency: {config.TARGET_LATENCY_MS} ms\n")
        f.write(f"Performance ratio: {avg_latency / config.TARGET_LATENCY_MS:.2f}\n")
    
    print("Performance report saved to output/performance_report.txt")


def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description="EchoSync ISL to Speech Demo")
    parser.add_argument("--mode", choices=["webcam", "video", "emotion", "performance"], 
                       default="webcam", help="Demo mode")
    parser.add_argument("--video", type=str, help="Video file path (for video mode)")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    print("EchoSync: Real-time ISL to Speech Translation")
    print("=" * 50)
    
    if args.mode == "webcam":
        demo_webcam()
    elif args.mode == "video":
        if not args.video:
            print("Error: Please provide video file path with --video")
            return
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return
        demo_video_file(args.video)
    elif args.mode == "emotion":
        demo_emotion_preview()
    elif args.mode == "performance":
        demo_performance_test()
    
    print("\nDemo completed!")


if __name__ == "__main__":
    main()
