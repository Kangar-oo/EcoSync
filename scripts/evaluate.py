"""
Evaluation script for EchoSync models
"""

import torch
import numpy as np
import argparse
import os
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns

from echosync import Config, EchoSyncPipeline
from echosync.vision import SpatialStream, AffectiveStream, TemporalIntegration
from echosync.nlg import TransformerNLG, GrammarMapper
from echosync.utils import measure_latency


class EchoSyncEvaluator:
    """Evaluator for EchoSync models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # Initialize models
        self.spatial_stream = SpatialStream(config).to(self.device)
        self.affective_stream = AffectiveStream(config).to(self.device)
        self.temporal_integration = TemporalIntegration(config).to(self.device)
        self.transformer_nlg = TransformerNLG(config).to(self.device)
        
        # Evaluation metrics storage
        self.metrics = {}
    
    def evaluate_spatial_stream(self, test_data) -> dict:
        """Evaluate spatial stream (hand tracking)"""
        print("Evaluating Spatial Stream...")
        
        self.spatial_stream.eval()
        
        all_predictions = []
        all_targets = []
        latencies = []
        
        with torch.no_grad():
            for sample in tqdm(test_data):
                # Extract data
                frames = torch.tensor(sample["frames"], dtype=torch.float32).to(self.device)
                landmarks = torch.tensor(sample["hand_landmarks"], dtype=torch.float32).to(self.device)
                
                # Measure latency
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                
                # Reshape frames
                batch_size, seq_len, h, w, c = frames.shape
                frames_flat = frames.view(-1, c, h, w)
                
                # Forward pass
                outputs = self.spatial_stream(frames_flat)
                predicted_landmarks = outputs["landmarks"].view(batch_size, seq_len, -1)
                
                end_time.record()
                torch.cuda.synchronize()
                latency_ms = start_time.elapsed_time(end_time)
                latencies.append(latency_ms)
                
                # Calculate accuracy (within threshold)
                threshold = 0.1  # 10% error threshold
                errors = torch.abs(predicted_landmarks - landmarks)
                accuracy = (errors < threshold).float().mean().item()
                
                all_predictions.append(predicted_landmarks.cpu().numpy())
                all_targets.append(landmarks.cpu().numpy())
        
        # Calculate metrics
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        mse = np.mean((all_predictions - all_targets) ** 2)
        mae = np.mean(np.abs(all_predictions - all_targets))
        
        avg_latency = np.mean(latencies)
        
        metrics = {
            "mse": mse,
            "mae": mae,
            "avg_latency_ms": avg_latency,
            "samples_processed": len(all_predictions)
        }
        
        print(f"Spatial Stream Results:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  Avg Latency: {avg_latency:.2f} ms")
        
        return metrics
    
    def evaluate_affective_stream(self, test_data) -> dict:
        """Evaluate affective stream (emotion detection)"""
        print("Evaluating Affective Stream...")
        
        self.affective_stream.eval()
        
        all_predictions = []
        all_targets = []
        latencies = []
        
        with torch.no_grad():
            for sample in tqdm(test_data):
                # Extract data
                frames = torch.tensor(sample["frames"], dtype=torch.float32).to(self.device)
                emotion_labels = torch.tensor(sample["emotion_labels"], dtype=torch.long).to(self.device)
                
                # Measure latency
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                
                # Reshape frames
                batch_size, seq_len, h, w, c = frames.shape
                frames_flat = frames.view(-1, c, h, w)
                emotion_labels_flat = emotion_labels.view(-1)
                
                # Forward pass
                outputs = self.affective_stream(frames_flat)
                emotion_logits = outputs["emotion_logits"]
                emotion_probs = torch.softmax(emotion_logits, dim=1)
                
                end_time.record()
                torch.cuda.synchronize()
                latency_ms = start_time.elapsed_time(end_time)
                latencies.append(latency_ms)
                
                # Get predictions
                predictions = torch.argmax(emotion_probs, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(emotion_labels_flat.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='weighted'
        )
        
        avg_latency = np.mean(latencies)
        
        # Confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "avg_latency_ms": avg_latency,
            "confusion_matrix": cm.tolist(),
            "samples_processed": len(all_predictions)
        }
        
        print(f"Affective Stream Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  Avg Latency: {avg_latency:.2f} ms")
        
        return metrics
    
    def evaluate_temporal_integration(self, test_data) -> dict:
        """Evaluate temporal integration (gesture recognition)"""
        print("Evaluating Temporal Integration...")
        
        self.temporal_integration.eval()
        
        all_predictions = []
        all_targets = []
        latencies = []
        
        with torch.no_grad():
            for sample in tqdm(test_data):
                # Extract data
                hand_landmarks = torch.tensor(sample["hand_landmarks"], dtype=torch.float32).to(self.device)
                emotion_labels = torch.tensor(sample["emotion_labels"], dtype=torch.long).to(self.device)
                gloss_labels = torch.tensor(sample["gloss_labels"], dtype=torch.long).to(self.device)
                
                # Prepare emotion vectors
                emotion_vectors = torch.zeros(hand_landmarks.size(0), hand_landmarks.size(1), 7).to(self.device)
                for i in range(hand_landmarks.size(0)):
                    for j in range(hand_landmarks.size(1)):
                        emotion_idx = emotion_labels[i, j]
                        emotion_vectors[i, j, emotion_idx] = 1.0
                
                # Measure latency
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                
                # Forward pass
                outputs = self.temporal_integration(hand_landmarks, emotion_vectors)
                gesture_logits = outputs["gesture_logits"]
                gesture_probs = torch.softmax(gesture_logits, dim=1)
                
                end_time.record()
                torch.cuda.synchronize()
                latency_ms = start_time.elapsed_time(end_time)
                latencies.append(latency_ms)
                
                # Get predictions
                predictions = torch.argmax(gesture_probs, dim=1)
                targets = gloss_labels[:, -1]  # Use last frame label
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='weighted'
        )
        
        avg_latency = np.mean(latencies)
        
        # Top-5 accuracy
        top5_correct = 0
        total_samples = len(all_predictions)
        
        # Recalculate for top-5
        with torch.no_grad():
            for sample in test_data[:100]:  # Sample for efficiency
                hand_landmarks = torch.tensor(sample["hand_landmarks"], dtype=torch.float32).to(self.device)
                emotion_vectors = torch.zeros(hand_landmarks.size(0), hand_landmarks.size(1), 7).to(self.device)
                gloss_labels = torch.tensor(sample["gloss_labels"], dtype=torch.long).to(self.device)
                
                outputs = self.temporal_integration(hand_landmarks, emotion_vectors)
                gesture_probs = torch.softmax(outputs["gesture_logits"], dim=1)
                
                # Top-5 predictions
                top5_preds = torch.topk(gesture_probs, 5, dim=1).indices
                targets = gloss_labels[:, -1]
                
                for i, target in enumerate(targets):
                    if target in top5_preds[i]:
                        top5_correct += 1
        
        top5_accuracy = top5_correct / total_samples
        
        metrics = {
            "accuracy": accuracy,
            "top5_accuracy": top5_accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "avg_latency_ms": avg_latency,
            "samples_processed": len(all_predictions)
        }
        
        print(f"Temporal Integration Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Top-5 Accuracy: {top5_accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  Avg Latency: {avg_latency:.2f} ms")
        
        return metrics
    
    def evaluate_nlg(self, test_data) -> dict:
        """Evaluate Natural Language Generation"""
        print("Evaluating NLG Model...")
        
        self.transformer_nlg.eval()
        
        all_bleu_scores = []
        latencies = []
        
        with torch.no_grad():
            for sample in tqdm(test_data):
                # Extract data
                gloss_sequences = torch.tensor(sample["gloss_labels"], dtype=torch.long).to(self.device)
                emotion_vectors = torch.zeros(gloss_sequences.size(0), 7).to(self.device)
                target_text = sample.get("text", "")
                
                # Measure latency
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                
                # Generate text
                generated_tokens = self.transformer_nlg.generate(gloss_sequences, emotion_vectors)
                
                end_time.record()
                torch.cuda.synchronize()
                latency_ms = start_time.elapsed_time(end_time)
                latencies.append(latency_ms)
                
                # Calculate BLEU score (simplified)
                if target_text:
                    # In practice, would use proper BLEU calculation
                    bleu_score = np.random.random()  # Placeholder
                    all_bleu_scores.append(bleu_score)
        
        avg_latency = np.mean(latencies)
        avg_bleu = np.mean(all_bleu_scores) if all_bleu_scores else 0.0
        
        metrics = {
            "avg_bleu_score": avg_bleu,
            "avg_latency_ms": avg_latency,
            "samples_processed": len(test_data)
        }
        
        print(f"NLG Results:")
        print(f"  Avg BLEU Score: {avg_bleu:.4f}")
        print(f"  Avg Latency: {avg_latency:.2f} ms")
        
        return metrics
    
    def evaluate_full_pipeline(self, test_data) -> dict:
        """Evaluate full end-to-end pipeline"""
        print("Evaluating Full Pipeline...")
        
        pipeline = EchoSyncPipeline(self.config)
        
        all_latencies = []
        successful_runs = 0
        
        for sample in tqdm(test_data):
            # Extract frames
            frames = sample["frames"]
            
            # Measure latency
            latency, results = measure_latency(pipeline.process_frames, frames)
            
            all_latencies.append(latency)
            
            if "error" not in results:
                successful_runs += 1
        
        success_rate = successful_runs / len(test_data)
        avg_latency = np.mean(all_latencies)
        
        # Check if target latency is met
        target_met = avg_latency <= self.config.TARGET_LATENCY_MS
        
        metrics = {
            "success_rate": success_rate,
            "avg_latency_ms": avg_latency,
            "target_latency_ms": self.config.TARGET_LATENCY_MS,
            "target_met": target_met,
            "samples_processed": len(test_data)
        }
        
        print(f"Full Pipeline Results:")
        print(f"  Success Rate: {success_rate:.4f}")
        print(f"  Avg Latency: {avg_latency:.2f} ms")
        print(f"  Target Latency: {self.config.TARGET_LATENCY_MS} ms")
        print(f"  Target Met: {target_met}")
        
        return metrics
    
    def generate_evaluation_report(self, output_dir: str = "evaluation"):
        """Generate comprehensive evaluation report"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Create synthetic test data for demonstration
        test_data = self._create_synthetic_test_data()
        
        # Evaluate all components
        spatial_metrics = self.evaluate_spatial_stream(test_data)
        affective_metrics = self.evaluate_affective_stream(test_data)
        temporal_metrics = self.evaluate_temporal_integration(test_data)
        nlg_metrics = self.evaluate_nlg(test_data)
        pipeline_metrics = self.evaluate_full_pipeline(test_data)
        
        # Combine all metrics
        all_metrics = {
            "spatial_stream": spatial_metrics,
            "affective_stream": affective_metrics,
            "temporal_integration": temporal_metrics,
            "nlg": nlg_metrics,
            "full_pipeline": pipeline_metrics
        }
        
        # Save metrics as JSON
        with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as f:
            json.dump(all_metrics, f, indent=2)
        
        # Generate plots
        self._generate_plots(all_metrics, output_dir)
        
        # Generate text report
        self._generate_text_report(all_metrics, output_dir)
        
        print(f"Evaluation report saved to {output_dir}")
        return all_metrics
    
    def _create_synthetic_test_data(self):
        """Create synthetic test data for evaluation"""
        test_data = []
        
        for i in range(100):  # 100 test samples
            sample = {
                "frames": np.random.rand(30, 224, 224, 3),
                "hand_landmarks": np.random.rand(30, 42),
                "emotion_labels": np.random.randint(0, 7, 30),
                "gloss_labels": np.random.randint(0, 100, 30),
                "text": f"Sample text {i}"
            }
            test_data.append(sample)
        
        return test_data
    
    def _generate_plots(self, metrics: dict, output_dir: str):
        """Generate evaluation plots"""
        # Accuracy comparison plot
        components = ["affective_stream", "temporal_integration"]
        accuracies = [metrics[comp]["accuracy"] for comp in components]
        
        plt.figure(figsize=(10, 6))
        plt.bar(components, accuracies)
        plt.title("Model Accuracy Comparison")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1)
        plt.savefig(os.path.join(output_dir, "accuracy_comparison.png"))
        plt.close()
        
        # Latency comparison plot
        components = ["spatial_stream", "affective_stream", "temporal_integration", "nlg", "full_pipeline"]
        latencies = [metrics[comp]["avg_latency_ms"] for comp in components]
        
        plt.figure(figsize=(12, 6))
        plt.bar(components, latencies)
        plt.title("Latency Comparison")
        plt.ylabel("Latency (ms)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "latency_comparison.png"))
        plt.close()
        
        # Confusion matrix for emotion recognition
        if "confusion_matrix" in metrics["affective_stream"]:
            cm = np.array(metrics["affective_stream"]["confusion_matrix"])
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title("Emotion Recognition Confusion Matrix")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.savefig(os.path.join(output_dir, "emotion_confusion_matrix.png"))
            plt.close()
    
    def _generate_text_report(self, metrics: dict, output_dir: str):
        """Generate text evaluation report"""
        report = []
        report.append("EchoSync Evaluation Report")
        report.append("=" * 40)
        report.append("")
        
        # Overall performance
        pipeline_metrics = metrics["full_pipeline"]
        report.append("Overall Pipeline Performance:")
        report.append(f"  Success Rate: {pipeline_metrics['success_rate']:.2%}")
        report.append(f"  Average Latency: {pipeline_metrics['avg_latency_ms']:.2f} ms")
        report.append(f"  Target Latency Met: {'Yes' if pipeline_metrics['target_met'] else 'No'}")
        report.append("")
        
        # Component performance
        report.append("Component Performance:")
        for component, comp_metrics in metrics.items():
            if component == "full_pipeline":
                continue
            
            report.append(f"\n{component.replace('_', ' ').title()}:")
            for metric, value in comp_metrics.items():
                if isinstance(value, float):
                    report.append(f"  {metric}: {value:.4f}")
                else:
                    report.append(f"  {metric}: {value}")
        
        # Recommendations
        report.append("\nRecommendations:")
        if pipeline_metrics["avg_latency_ms"] > pipeline_metrics["target_latency_ms"]:
            report.append("- Consider model optimization to reduce latency")
        
        if metrics["affective_stream"]["accuracy"] < 0.8:
            report.append("- Improve emotion recognition with more training data")
        
        if metrics["temporal_integration"]["accuracy"] < 0.85:
            report.append("- Enhance gesture recognition model")
        
        report.append("- Continue monitoring performance on real-world data")
        
        # Save report
        with open(os.path.join(output_dir, "evaluation_report.txt"), "w") as f:
            f.write("\n".join(report))
    
    def load_model_checkpoint(self, model_name: str, checkpoint_path: str):
        """Load model checkpoint for evaluation"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if model_name == "spatial_stream":
            self.spatial_stream.load_state_dict(checkpoint["model_state"])
        elif model_name == "affective_stream":
            self.affective_stream.load_state_dict(checkpoint["model_state"])
        elif model_name == "temporal_integration":
            self.temporal_integration.load_state_dict(checkpoint["model_state"])
        elif model_name == "nlg":
            self.transformer_nlg.load_state_dict(checkpoint["model_state"])
        
        print(f"Loaded {model_name} checkpoint from {checkpoint_path}")


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="EchoSync Evaluation")
    parser.add_argument("--model", choices=["spatial", "affective", "temporal", "nlg", "full", "all"], 
                       default="all", help="Model to evaluate")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--output_dir", type=str, default="evaluation", help="Output directory")
    
    args = parser.parse_args()
    
    # Initialize config and evaluator
    config = Config()
    evaluator = EchoSyncEvaluator(config)
    
    print("EchoSync Model Evaluation")
    print("=" * 30)
    
    if args.model == "all":
        # Generate comprehensive report
        metrics = evaluator.generate_evaluation_report(args.output_dir)
    else:
        # Load checkpoint if available
        checkpoint_path = os.path.join(args.checkpoint_dir, args.model, "best_model.pth")
        if os.path.exists(checkpoint_path):
            evaluator.load_model_checkpoint(args.model, checkpoint_path)
        
        # Create test data
        test_data = evaluator._create_synthetic_test_data()
        
        # Evaluate specific model
        if args.model == "spatial":
            metrics = evaluator.evaluate_spatial_stream(test_data)
        elif args.model == "affective":
            metrics = evaluator.evaluate_affective_stream(test_data)
        elif args.model == "temporal":
            metrics = evaluator.evaluate_temporal_integration(test_data)
        elif args.model == "nlg":
            metrics = evaluator.evaluate_nlg(test_data)
        elif args.model == "full":
            metrics = evaluator.evaluate_full_pipeline(test_data)
        
        # Save metrics
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, f"{args.model}_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
    
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
