"""
Delby Cortex Inference Pipeline
===============================
Real-time inference using the Gemini-conditioned UNet-Transformer model.
Includes efficient wake model routing for production deployment.
"""

import tensorflow as tf
import numpy as np
import cv2
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import threading
from queue import Queue
import argparse

# Import cortex models
from cortex_model import (
    CortexUNet, CortexWakeModel, SimpleTokenizer,
    GeminiConditioner, DelbyCortex
)


# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

@dataclass
class InferenceConfig:
    """Configuration for Cortex inference."""
    wake_threshold: float = 0.5  # Threshold for waking full model
    risk_threshold: float = 0.7  # High risk always wakes full model
    image_size: Tuple[int, int] = (224, 224)
    max_text_length: int = 256
    use_gpu: bool = True
    batch_size: int = 1
    cache_gemini_responses: bool = True
    gemini_cache_ttl: float = 2.0  # seconds


# ============================================================================
# CORTEX INFERENCE ENGINE
# ============================================================================

class CortexInferenceEngine:
    """
    Production inference engine for Delby Cortex.

    Features:
    - Efficient wake model routing
    - Gemini 3 response caching
    - Real-time frame processing
    - Batch inference support
    - Thread-safe operation
    """

    def __init__(
        self,
        model_dir: str,
        api_key: str,
        config: Optional[InferenceConfig] = None
    ):
        self.config = config or InferenceConfig()
        self.model_dir = Path(model_dir)

        # Configure GPU
        if self.config.use_gpu:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"Using GPU: {gpus[0].name}")
            else:
                print("No GPU found, using CPU")

        # Load tokenizer
        tokenizer_path = self.model_dir / "tokenizer.json"
        self.tokenizer = SimpleTokenizer()
        if tokenizer_path.exists():
            self.tokenizer.load(str(tokenizer_path))
        else:
            print("Warning: No tokenizer found, using default")

        # Load models
        self._load_models()

        # Initialize Gemini
        self.gemini = GeminiConditioner(api_key)

        # Response cache
        self._gemini_cache = {}
        self._cache_timestamps = {}
        self._cache_lock = threading.Lock()

        # Statistics
        self.stats = {
            'total_inferences': 0,
            'wake_model_only': 0,
            'full_model_used': 0,
            'avg_wake_latency_ms': 0,
            'avg_full_latency_ms': 0,
            'cache_hits': 0
        }

    def _load_models(self):
        """Load wake and full models."""
        # Wake model
        self.wake_model = CortexWakeModel()
        dummy_input = {
            'image': tf.zeros([1, 224, 224, 3]),
            'text_tokens': tf.zeros([1, 256], dtype=tf.int32)
        }
        _ = self.wake_model(dummy_input)

        wake_weights = self.model_dir / "wake_model_best.weights.h5"
        if wake_weights.exists():
            self.wake_model.load_weights(str(wake_weights))
            print("Loaded wake model weights")
        else:
            print("Warning: Wake model weights not found, using random initialization")

        # Full model
        self.full_model = CortexUNet()
        _ = self.full_model(dummy_input)

        full_weights = self.model_dir / "cortex_unet_best.weights.h5"
        if full_weights.exists():
            self.full_model.load_weights(str(full_weights))
            print("Loaded full model weights")
        else:
            print("Warning: Full model weights not found, using random initialization")

        print(f"Wake model params: {self.wake_model.count_params():,}")
        print(f"Full model params: {self.full_model.count_params():,}")

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input."""
        # Resize
        if image.shape[:2] != self.config.image_size:
            image = cv2.resize(image, self.config.image_size)

        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        return image

    def _get_gemini_response(self, context: str, frame: Optional[np.ndarray] = None) -> str:
        """Get Gemini response with caching."""
        cache_key = hash(context[:100])  # Use first 100 chars as cache key

        with self._cache_lock:
            # Check cache
            if self.config.cache_gemini_responses and cache_key in self._gemini_cache:
                cache_time = self._cache_timestamps.get(cache_key, 0)
                if time.time() - cache_time < self.config.gemini_cache_ttl:
                    self.stats['cache_hits'] += 1
                    return self._gemini_cache[cache_key]

        # Get fresh response
        if frame is not None:
            # Save temp frame for vision analysis
            temp_path = "/tmp/cortex_temp_frame.jpg"
            cv2.imwrite(temp_path, frame)
            response = self.gemini.analyze_video_frame(temp_path, context)
        else:
            response = self.gemini.get_conditioning(context)

        # Cache response
        with self._cache_lock:
            self._gemini_cache[cache_key] = response
            self._cache_timestamps[cache_key] = time.time()

        return response

    @tf.function
    def _run_wake_model(self, inputs: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """Run wake model (compiled for speed)."""
        return self.wake_model(inputs, training=False)

    @tf.function
    def _run_full_model(self, inputs: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """Run full model (compiled for speed)."""
        return self.full_model(inputs, training=False)

    def predict(
        self,
        frame: np.ndarray,
        context: str = "",
        force_full_model: bool = False,
        return_timing: bool = False
    ) -> Dict:
        """
        Run inference on a single frame.

        Args:
            frame: BGR image from camera/video
            context: Additional context (previous events, etc.)
            force_full_model: Skip wake model and always use full model
            return_timing: Include timing information in output

        Returns:
            Dictionary with predictions and metadata
        """
        timings = {}
        start_time = time.time()

        # Preprocess
        t0 = time.time()
        image = self._preprocess_image(frame)
        image_batch = np.expand_dims(image, 0)
        timings['preprocess_ms'] = (time.time() - t0) * 1000

        # Get Gemini response
        t0 = time.time()
        gemini_response = self._get_gemini_response(context, frame)
        timings['gemini_ms'] = (time.time() - t0) * 1000

        # Tokenize
        t0 = time.time()
        text_tokens = self.tokenizer.encode_batch([gemini_response])
        timings['tokenize_ms'] = (time.time() - t0) * 1000

        # Prepare inputs
        inputs = {
            'image': tf.constant(image_batch, dtype=tf.float32),
            'text_tokens': tf.constant(text_tokens, dtype=tf.int32)
        }

        self.stats['total_inferences'] += 1

        result = {
            'gemini_analysis': gemini_response,
            'timestamp': time.time()
        }

        if not force_full_model:
            # Run wake model first
            t0 = time.time()
            wake_output = self._run_wake_model(inputs)
            wake_latency = (time.time() - t0) * 1000
            timings['wake_model_ms'] = wake_latency

            wake_prob = float(wake_output['wake_probability'][0, 0])
            complexity = float(wake_output['complexity'][0, 0])
            risk = float(wake_output['risk'][0, 0])

            result['wake_probability'] = wake_prob
            result['complexity'] = complexity
            result['risk'] = risk

            # Update running average
            n = self.stats['total_inferences']
            self.stats['avg_wake_latency_ms'] = (
                self.stats['avg_wake_latency_ms'] * (n - 1) + wake_latency
            ) / n

            # Decide whether to wake full model
            use_full = (wake_prob > self.config.wake_threshold or
                       risk > self.config.risk_threshold)
        else:
            use_full = True
            result['wake_probability'] = 1.0
            result['complexity'] = 1.0
            result['risk'] = 0.5

        if use_full:
            # Run full model
            t0 = time.time()
            full_output = self._run_full_model(inputs)
            full_latency = (time.time() - t0) * 1000
            timings['full_model_ms'] = full_latency

            self.stats['full_model_used'] += 1

            # Update running average
            n = self.stats['full_model_used']
            self.stats['avg_full_latency_ms'] = (
                self.stats['avg_full_latency_ms'] * (n - 1) + full_latency
            ) / n

            result['used_full_model'] = True
            result['steering'] = float(full_output['steering'][0, 0])
            result['acceleration'] = float(full_output['acceleration'][0, 0])
            result['brake'] = float(full_output['brake'][0, 0])
            result['turn_signal'] = self._decode_turn_signal(full_output['turn_signal'][0].numpy())
            result['lane_change'] = self._decode_lane_change(full_output['lane_change'][0].numpy())
            result['stop_probability'] = float(full_output['stop'][0, 0])
            result['confidence'] = float(full_output['confidence'][0, 0])

        else:
            # Use wake model's simple prediction
            self.stats['wake_model_only'] += 1

            simple_probs = wake_output['simple_action'][0].numpy()
            simple_actions = ['forward', 'slow', 'stop', 'turn']
            best_action = simple_actions[np.argmax(simple_probs)]

            result['used_full_model'] = False
            result['simple_action'] = best_action
            result['simple_action_confidence'] = float(np.max(simple_probs))

            # Derive basic controls from simple action
            if best_action == 'forward':
                result['steering'] = 0.0
                result['acceleration'] = 0.3
                result['brake'] = 0.0
            elif best_action == 'slow':
                result['steering'] = 0.0
                result['acceleration'] = 0.0
                result['brake'] = 0.3
            elif best_action == 'stop':
                result['steering'] = 0.0
                result['acceleration'] = 0.0
                result['brake'] = 1.0
            elif best_action == 'turn':
                result['steering'] = 0.3  # Default slight turn
                result['acceleration'] = 0.2
                result['brake'] = 0.0

        # Total timing
        timings['total_ms'] = (time.time() - start_time) * 1000

        if return_timing:
            result['timings'] = timings

        return result

    def _decode_turn_signal(self, probs: np.ndarray) -> str:
        """Decode turn signal prediction."""
        labels = ['none', 'left', 'right']
        return labels[np.argmax(probs)]

    def _decode_lane_change(self, probs: np.ndarray) -> str:
        """Decode lane change prediction."""
        labels = ['none', 'left', 'right']
        return labels[np.argmax(probs)]

    def predict_batch(
        self,
        frames: List[np.ndarray],
        contexts: List[str]
    ) -> List[Dict]:
        """Run batch inference."""
        results = []
        for frame, context in zip(frames, contexts):
            result = self.predict(frame, context)
            results.append(result)
        return results

    def get_stats(self) -> Dict:
        """Get inference statistics."""
        stats = self.stats.copy()
        if stats['total_inferences'] > 0:
            stats['wake_only_ratio'] = stats['wake_model_only'] / stats['total_inferences']
            stats['full_model_ratio'] = stats['full_model_used'] / stats['total_inferences']
        return stats


# ============================================================================
# VIDEO INFERENCE
# ============================================================================

class VideoInference:
    """Process video files with Cortex inference."""

    def __init__(self, engine: CortexInferenceEngine):
        self.engine = engine

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        sample_rate: int = 1,  # Process every Nth frame
        visualize: bool = True
    ) -> List[Dict]:
        """
        Process a video file and return predictions.

        Args:
            video_path: Path to input video
            output_path: Path for output video with annotations (optional)
            sample_rate: Process every Nth frame
            visualize: Whether to draw visualizations

        Returns:
            List of predictions for each processed frame
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")

        # Output video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps / sample_rate, (width, height))

        results = []
        frame_idx = 0
        context = ""

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                # Run inference
                result = self.engine.predict(frame, context, return_timing=True)
                result['frame_idx'] = frame_idx
                result['timestamp_sec'] = frame_idx / fps
                results.append(result)

                # Update context for next frame
                context = self._build_context(result)

                # Visualize
                if visualize or writer:
                    annotated = self._annotate_frame(frame, result)
                    if writer:
                        writer.write(annotated)

                # Progress
                if frame_idx % (sample_rate * 30) == 0:
                    progress = frame_idx / total_frames * 100
                    print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames})")

            frame_idx += 1

        cap.release()
        if writer:
            writer.release()

        # Print stats
        stats = self.engine.get_stats()
        print(f"\nInference Statistics:")
        print(f"  Total frames processed: {len(results)}")
        print(f"  Wake model only: {stats.get('wake_only_ratio', 0)*100:.1f}%")
        print(f"  Full model used: {stats.get('full_model_ratio', 0)*100:.1f}%")
        print(f"  Avg wake latency: {stats.get('avg_wake_latency_ms', 0):.1f}ms")
        print(f"  Avg full latency: {stats.get('avg_full_latency_ms', 0):.1f}ms")

        return results

    def _build_context(self, result: Dict) -> str:
        """Build context string from previous result."""
        parts = []
        if result.get('used_full_model'):
            parts.append(f"Previous: steering={result.get('steering', 0):.2f}")
            parts.append(f"accel={result.get('acceleration', 0):.2f}")
            parts.append(f"brake={result.get('brake', 0):.2f}")
        else:
            parts.append(f"Previous action: {result.get('simple_action', 'unknown')}")

        parts.append(f"Risk: {result.get('risk', 0.5):.2f}")
        return ", ".join(parts)

    def _annotate_frame(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """Add visual annotations to frame."""
        annotated = frame.copy()
        h, w = frame.shape[:2]

        # Background panel
        cv2.rectangle(annotated, (10, 10), (400, 200), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (400, 200), (100, 100, 100), 2)

        # Title
        title = "CORTEX - Full Model" if result.get('used_full_model') else "CORTEX - Wake Only"
        color = (0, 255, 0) if result.get('used_full_model') else (255, 255, 0)
        cv2.putText(annotated, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Predictions
        y = 60
        cv2.putText(annotated, f"Steering: {result.get('steering', 0):.2f}",
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(annotated, f"Accel: {result.get('acceleration', 0):.2f}",
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(annotated, f"Brake: {result.get('brake', 0):.2f}",
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(annotated, f"Risk: {result.get('risk', 0):.2f}",
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(annotated, f"Complexity: {result.get('complexity', 0):.2f}",
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Timing
        if 'timings' in result:
            y += 30
            cv2.putText(annotated, f"Latency: {result['timings'].get('total_ms', 0):.0f}ms",
                       (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Steering visualization
        center_x = w // 2
        wheel_y = h - 100
        steering = result.get('steering', 0)
        steer_x = int(center_x + steering * 100)
        cv2.line(annotated, (center_x, wheel_y), (steer_x, wheel_y - 50), (0, 255, 255), 3)
        cv2.circle(annotated, (center_x, wheel_y), 10, (255, 255, 255), -1)

        return annotated


# ============================================================================
# REAL-TIME STREAM INFERENCE
# ============================================================================

class RealTimeInference:
    """Real-time inference from camera or video stream."""

    def __init__(self, engine: CortexInferenceEngine):
        self.engine = engine
        self.running = False
        self.frame_queue = Queue(maxsize=10)
        self.result_queue = Queue(maxsize=10)

    def start(self, source: int = 0):
        """Start real-time inference from camera."""
        self.running = True

        # Capture thread
        def capture_loop():
            cap = cv2.VideoCapture(source)
            while self.running:
                ret, frame = cap.read()
                if ret and not self.frame_queue.full():
                    self.frame_queue.put(frame)
            cap.release()

        # Inference thread
        def inference_loop():
            context = ""
            while self.running:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                    result = self.engine.predict(frame, context)
                    context = f"Previous risk: {result.get('risk', 0.5):.2f}"
                    if not self.result_queue.full():
                        self.result_queue.put((frame, result))

        capture_thread = threading.Thread(target=capture_loop)
        inference_thread = threading.Thread(target=inference_loop)

        capture_thread.start()
        inference_thread.start()

        # Display loop
        video_inf = VideoInference(self.engine)
        while self.running:
            if not self.result_queue.empty():
                frame, result = self.result_queue.get()
                annotated = video_inf._annotate_frame(frame, result)
                cv2.imshow('Cortex Real-Time', annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False

        cv2.destroyAllWindows()
        capture_thread.join()
        inference_thread.join()

    def stop(self):
        """Stop real-time inference."""
        self.running = False


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Delby Cortex Inference")
    parser.add_argument('--mode', type=str, required=True,
                       choices=['video', 'realtime', 'single'],
                       help='Inference mode')
    parser.add_argument('--model_dir', type=str, default='./cortex_models',
                       help='Directory with trained models')
    parser.add_argument('--api_key', type=str, default=os.environ.get('GOOGLE_API_KEY', ''),
                       help='Google API key for Gemini')
    parser.add_argument('--input', type=str, default='0',
                       help='Input video path or camera index')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video path')
    parser.add_argument('--sample_rate', type=int, default=1,
                       help='Process every Nth frame')
    parser.add_argument('--wake_threshold', type=float, default=0.5,
                       help='Wake model threshold')

    args = parser.parse_args()

    if not args.api_key:
        print("Warning: No API key provided. Gemini conditioning will fail.")

    # Configure
    config = InferenceConfig(
        wake_threshold=args.wake_threshold
    )

    # Create engine
    engine = CortexInferenceEngine(
        model_dir=args.model_dir,
        api_key=args.api_key,
        config=config
    )

    if args.mode == 'video':
        video_inf = VideoInference(engine)
        results = video_inf.process_video(
            video_path=args.input,
            output_path=args.output,
            sample_rate=args.sample_rate
        )

        # Save results
        if args.output:
            results_path = args.output.replace('.mp4', '_results.json')
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"Results saved to: {results_path}")

    elif args.mode == 'realtime':
        source = int(args.input) if args.input.isdigit() else args.input
        rt_inf = RealTimeInference(engine)
        rt_inf.start(source)

    elif args.mode == 'single':
        # Single image inference
        frame = cv2.imread(args.input)
        if frame is None:
            print(f"Error: Could not load image: {args.input}")
            return

        result = engine.predict(frame, return_timing=True)
        print("\nInference Result:")
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
