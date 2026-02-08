"""
Delby Cortex Training Pipeline
==============================
Training code for the text-conditioned UNet with Transformer bottleneck.
Uses Gemini 3 responses to generate conditioning for action prediction.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import mixed_precision
import numpy as np
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import argparse

# Import cortex models
from cortex_model import (
    CortexUNet, CortexWakeModel, SimpleTokenizer,
    GeminiConditioner, DelbyCortex
)


# ============================================================================
# DATA GENERATOR
# ============================================================================

class CortexDataGenerator(keras.utils.Sequence):
    """
    Data generator for Cortex training.
    Loads images, Gemini responses, and action labels.
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer: SimpleTokenizer,
        batch_size: int = 16,
        image_size: Tuple[int, int] = (224, 224),
        shuffle: bool = True,
        augment: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.image_size = image_size
        self.shuffle = shuffle
        self.augment = augment

        # Load dataset manifest
        self.samples = self._load_manifest()
        self.indices = np.arange(len(self.samples))

        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_manifest(self) -> List[Dict]:
        """Load dataset manifest with image paths, text, and labels."""
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path, 'r') as f:
                return json.load(f)

        # If no manifest, create synthetic data structure for training
        print("Warning: No manifest found. Using synthetic data structure.")
        return [{'id': i, 'synthetic': True} for i in range(1000)]

    def __len__(self) -> int:
        return len(self.samples) // self.batch_size

    def __getitem__(self, idx: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Get a batch of data."""
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]

        images = []
        text_tokens = []
        labels = {
            'steering': [],
            'acceleration': [],
            'brake': [],
            'turn_signal': [],
            'lane_change': [],
            'stop': [],
            'confidence': []
        }

        for i in batch_indices:
            sample = self.samples[i]

            if sample.get('synthetic', False):
                # Generate synthetic data for testing
                img, tokens, sample_labels = self._generate_synthetic_sample()
            else:
                img, tokens, sample_labels = self._load_sample(sample)

            images.append(img)
            text_tokens.append(tokens)
            for key in labels:
                labels[key].append(sample_labels[key])

        # Stack into batches
        inputs = {
            'image': np.array(images, dtype=np.float32),
            'text_tokens': np.array(text_tokens, dtype=np.int32)
        }

        outputs = {key: np.array(val, dtype=np.float32) for key, val in labels.items()}

        return inputs, outputs

    def _load_sample(self, sample: Dict) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Load a real sample from disk."""
        # Load image
        img_path = self.data_dir / sample['image_path']
        img = keras.preprocessing.image.load_img(img_path, target_size=self.image_size)
        img = keras.preprocessing.image.img_to_array(img) / 255.0

        # Apply augmentation
        if self.augment:
            img = self._augment_image(img)

        # Tokenize text
        tokens = self.tokenizer.encode(sample['gemini_response'])

        # Labels
        labels = {
            'steering': [sample.get('steering', 0.0)],
            'acceleration': [sample.get('acceleration', 0.0)],
            'brake': [sample.get('brake', 0.0)],
            'turn_signal': sample.get('turn_signal', [1, 0, 0]),  # one-hot
            'lane_change': sample.get('lane_change', [1, 0, 0]),  # one-hot
            'stop': [sample.get('stop', 0.0)],
            'confidence': [sample.get('confidence', 1.0)]
        }

        return img, tokens, labels

    def _generate_synthetic_sample(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Generate synthetic training sample."""
        # Random image
        img = np.random.rand(*self.image_size, 3).astype(np.float32)

        # Random text tokens
        tokens = np.random.randint(0, 1000, size=(256,))

        # Random labels
        labels = {
            'steering': [np.random.uniform(-1, 1)],
            'acceleration': [np.random.uniform(0, 1)],
            'brake': [np.random.uniform(0, 1)],
            'turn_signal': np.random.dirichlet([1, 1, 1]).tolist(),
            'lane_change': np.random.dirichlet([1, 1, 1]).tolist(),
            'stop': [np.random.uniform(0, 1)],
            'confidence': [np.random.uniform(0.5, 1.0)]
        }

        return img, tokens, labels

    def _augment_image(self, img: np.ndarray) -> np.ndarray:
        """Apply data augmentation."""
        # Random brightness
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            img = np.clip(img * factor, 0, 1)

        # Random contrast
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            mean = np.mean(img)
            img = np.clip((img - mean) * factor + mean, 0, 1)

        # Random horizontal flip (careful with steering!)
        # Note: In real training, you'd also flip the steering angle
        # if np.random.random() > 0.5:
        #     img = np.fliplr(img)

        return img

    def on_epoch_end(self):
        """Shuffle at end of epoch."""
        if self.shuffle:
            np.random.shuffle(self.indices)


# ============================================================================
# WAKE MODEL DATA GENERATOR
# ============================================================================

class WakeModelDataGenerator(keras.utils.Sequence):
    """Data generator for training the wake/sentinel model."""

    def __init__(
        self,
        data_dir: str,
        tokenizer: SimpleTokenizer,
        batch_size: int = 32,
        image_size: Tuple[int, int] = (224, 224),
        shuffle: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.image_size = image_size
        self.shuffle = shuffle

        self.samples = self._load_manifest()
        self.indices = np.arange(len(self.samples))

        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_manifest(self) -> List[Dict]:
        manifest_path = self.data_dir / "wake_manifest.json"
        if manifest_path.exists():
            with open(manifest_path, 'r') as f:
                return json.load(f)
        return [{'id': i, 'synthetic': True} for i in range(2000)]

    def __len__(self) -> int:
        return len(self.samples) // self.batch_size

    def __getitem__(self, idx: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]

        images = []
        text_tokens = []
        labels = {
            'wake_probability': [],
            'complexity': [],
            'simple_action': [],
            'risk': []
        }

        for i in batch_indices:
            sample = self.samples[i]

            if sample.get('synthetic', False):
                img, tokens, sample_labels = self._generate_synthetic()
            else:
                img, tokens, sample_labels = self._load_sample(sample)

            images.append(img)
            text_tokens.append(tokens)
            for key in labels:
                labels[key].append(sample_labels[key])

        inputs = {
            'image': np.array(images, dtype=np.float32),
            'text_tokens': np.array(text_tokens, dtype=np.int32)
        }
        outputs = {key: np.array(val, dtype=np.float32) for key, val in labels.items()}

        return inputs, outputs

    def _generate_synthetic(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        img = np.random.rand(*self.image_size, 3).astype(np.float32)
        tokens = np.random.randint(0, 1000, size=(256,))

        # Correlate complexity with wake probability
        complexity = np.random.uniform(0, 1)
        risk = np.random.uniform(0, 1)
        wake_prob = min(1.0, complexity * 0.5 + risk * 0.5 + np.random.uniform(-0.1, 0.1))

        labels = {
            'wake_probability': [wake_prob],
            'complexity': [complexity],
            'simple_action': np.random.dirichlet([1, 1, 1, 1]).tolist(),
            'risk': [risk]
        }

        return img, tokens, labels

    def _load_sample(self, sample: Dict) -> Tuple[np.ndarray, np.ndarray, Dict]:
        img_path = self.data_dir / sample['image_path']
        img = keras.preprocessing.image.load_img(img_path, target_size=self.image_size)
        img = keras.preprocessing.image.img_to_array(img) / 255.0

        tokens = self.tokenizer.encode(sample['gemini_response'])

        labels = {
            'wake_probability': [sample.get('needs_full_model', 0.5)],
            'complexity': [sample.get('complexity', 0.5)],
            'simple_action': sample.get('simple_action', [0.25, 0.25, 0.25, 0.25]),
            'risk': [sample.get('risk', 0.5)]
        }

        return img, tokens, labels

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ============================================================================
# CUSTOM LOSSES
# ============================================================================

class CortexLoss(keras.losses.Loss):
    """Combined loss for Cortex model."""

    def __init__(
        self,
        steering_weight: float = 2.0,
        acceleration_weight: float = 1.0,
        brake_weight: float = 1.5,
        turn_signal_weight: float = 0.5,
        lane_change_weight: float = 0.5,
        stop_weight: float = 2.0,
        confidence_weight: float = 0.5,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.weights = {
            'steering': steering_weight,
            'acceleration': acceleration_weight,
            'brake': brake_weight,
            'turn_signal': turn_signal_weight,
            'lane_change': lane_change_weight,
            'stop': stop_weight,
            'confidence': confidence_weight
        }

        self.mse = keras.losses.MeanSquaredError()
        self.bce = keras.losses.BinaryCrossentropy()
        self.cce = keras.losses.CategoricalCrossentropy()

    def call(self, y_true: Dict, y_pred: Dict) -> tf.Tensor:
        total_loss = 0.0

        # Steering: MSE (continuous)
        total_loss += self.weights['steering'] * self.mse(y_true['steering'], y_pred['steering'])

        # Acceleration: MSE
        total_loss += self.weights['acceleration'] * self.mse(y_true['acceleration'], y_pred['acceleration'])

        # Brake: BCE
        total_loss += self.weights['brake'] * self.bce(y_true['brake'], y_pred['brake'])

        # Turn signal: CCE (categorical)
        total_loss += self.weights['turn_signal'] * self.cce(y_true['turn_signal'], y_pred['turn_signal'])

        # Lane change: CCE
        total_loss += self.weights['lane_change'] * self.cce(y_true['lane_change'], y_pred['lane_change'])

        # Stop: BCE
        total_loss += self.weights['stop'] * self.bce(y_true['stop'], y_pred['stop'])

        # Confidence: BCE
        total_loss += self.weights['confidence'] * self.bce(y_true['confidence'], y_pred['confidence'])

        return total_loss


class WakeLoss(keras.losses.Loss):
    """Loss for wake model."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bce = keras.losses.BinaryCrossentropy()
        self.cce = keras.losses.CategoricalCrossentropy()

    def call(self, y_true: Dict, y_pred: Dict) -> tf.Tensor:
        loss = 0.0
        loss += 2.0 * self.bce(y_true['wake_probability'], y_pred['wake_probability'])
        loss += 1.0 * self.bce(y_true['complexity'], y_pred['complexity'])
        loss += 1.0 * self.cce(y_true['simple_action'], y_pred['simple_action'])
        loss += 1.5 * self.bce(y_true['risk'], y_pred['risk'])
        return loss


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_wake_model(
    data_dir: str,
    output_dir: str,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    validation_split: float = 0.2
):
    """Train the wake/sentinel model."""

    print("=" * 60)
    print("Training Wake Model (Sentinel)")
    print("=" * 60)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize tokenizer
    tokenizer = SimpleTokenizer()

    # Create data generators
    train_gen = WakeModelDataGenerator(
        data_dir=data_dir,
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=True
    )

    val_gen = WakeModelDataGenerator(
        data_dir=data_dir,
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=False
    )

    # Create model
    model = CortexWakeModel()

    # Build model with dummy input
    dummy_input = {
        'image': tf.zeros([1, 224, 224, 3]),
        'text_tokens': tf.zeros([1, 256], dtype=tf.int32)
    }
    _ = model(dummy_input)

    print(f"Wake Model Parameters: {model.count_params():,}")

    # Compile
    optimizer = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-5)

    # Custom training step
    @tf.function
    def train_step(inputs, labels):
        with tf.GradientTape() as tape:
            predictions = model(inputs, training=True)
            loss = WakeLoss()(labels, predictions)

        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    # Training loop
    best_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # Training
        train_losses = []
        for batch_idx in range(len(train_gen)):
            inputs, labels = train_gen[batch_idx]
            loss = train_step(inputs, labels)
            train_losses.append(float(loss))

            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(train_gen)} - Loss: {loss:.4f}")

        avg_train_loss = np.mean(train_losses)
        history['train_loss'].append(avg_train_loss)

        # Validation
        val_losses = []
        for batch_idx in range(len(val_gen)):
            inputs, labels = val_gen[batch_idx]
            predictions = model(inputs, training=False)
            loss = WakeLoss()(labels, predictions)
            val_losses.append(float(loss))

        avg_val_loss = np.mean(val_losses)
        history['val_loss'].append(avg_val_loss)

        print(f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            model.save_weights(str(output_path / "wake_model_best.weights.h5"))
            print("  Saved best model!")

        train_gen.on_epoch_end()

    # Save final model and history
    model.save_weights(str(output_path / "wake_model_final.weights.h5"))
    with open(output_path / "wake_training_history.json", 'w') as f:
        json.dump(history, f)

    print("\nWake model training complete!")
    return model, history


def train_full_model(
    data_dir: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    use_mixed_precision: bool = True
):
    """Train the full CortexUNet model."""

    print("=" * 60)
    print("Training Full CortexUNet Model")
    print("=" * 60)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Enable mixed precision for faster training
    if use_mixed_precision:
        mixed_precision.set_global_policy('mixed_float16')
        print("Using mixed precision training")

    # Initialize tokenizer
    tokenizer = SimpleTokenizer()

    # Create data generators
    train_gen = CortexDataGenerator(
        data_dir=data_dir,
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=True,
        augment=True
    )

    val_gen = CortexDataGenerator(
        data_dir=data_dir,
        tokenizer=tokenizer,
        batch_size=batch_size,
        shuffle=False,
        augment=False
    )

    # Create model
    model = CortexUNet()

    # Build model
    dummy_input = {
        'image': tf.zeros([1, 224, 224, 3]),
        'text_tokens': tf.zeros([1, 256], dtype=tf.int32)
    }
    _ = model(dummy_input)

    print(f"Full Model Parameters: {model.count_params():,}")

    # Optimizer with learning rate schedule
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=epochs * len(train_gen),
        alpha=0.1
    )
    optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-5)

    if use_mixed_precision:
        optimizer = mixed_precision.LossScaleOptimizer(optimizer)

    # Loss function
    loss_fn = CortexLoss()

    @tf.function
    def train_step(inputs, labels):
        with tf.GradientTape() as tape:
            predictions = model(inputs, training=True)
            loss = loss_fn(labels, predictions)

            if use_mixed_precision:
                scaled_loss = optimizer.get_scaled_loss(loss)

        if use_mixed_precision:
            scaled_gradients = tape.gradient(scaled_loss, model.trainable_variables)
            gradients = optimizer.get_unscaled_gradients(scaled_gradients)
        else:
            gradients = tape.gradient(loss, model.trainable_variables)

        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    # Training loop
    best_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # Training
        train_losses = []
        for batch_idx in range(len(train_gen)):
            inputs, labels = train_gen[batch_idx]
            loss = train_step(inputs, labels)
            train_losses.append(float(loss))

            if batch_idx % 20 == 0:
                print(f"  Batch {batch_idx}/{len(train_gen)} - Loss: {loss:.4f}")

        avg_train_loss = np.mean(train_losses)
        history['train_loss'].append(avg_train_loss)

        # Validation
        val_losses = []
        for batch_idx in range(len(val_gen)):
            inputs, labels = val_gen[batch_idx]
            predictions = model(inputs, training=False)
            loss = loss_fn(labels, predictions)
            val_losses.append(float(loss))

        avg_val_loss = np.mean(val_losses)
        history['val_loss'].append(avg_val_loss)

        print(f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            model.save_weights(str(output_path / "cortex_unet_best.weights.h5"))
            print("  Saved best model!")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.save_weights(str(output_path / f"cortex_unet_epoch_{epoch+1}.weights.h5"))

        train_gen.on_epoch_end()

    # Save final model
    model.save_weights(str(output_path / "cortex_unet_final.weights.h5"))
    tokenizer.save(str(output_path / "tokenizer.json"))

    with open(output_path / "training_history.json", 'w') as f:
        json.dump(history, f)

    print("\nFull model training complete!")
    return model, history


# ============================================================================
# GEMINI DATA GENERATION
# ============================================================================

def generate_gemini_training_data(
    video_dir: str,
    output_dir: str,
    api_key: str,
    samples_per_video: int = 10
):
    """
    Generate training data by running Gemini 3 on video frames.
    This creates the text conditioning data for training.
    """
    import cv2
    from pathlib import Path

    print("=" * 60)
    print("Generating Gemini 3 Training Data")
    print("=" * 60)

    video_path = Path(video_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    (output_path / "frames").mkdir(exist_ok=True)

    gemini = GeminiConditioner(api_key)
    manifest = []

    video_files = list(video_path.glob("*.mp4")) + list(video_path.glob("*.avi"))
    print(f"Found {len(video_files)} videos")

    for video_file in video_files:
        print(f"\nProcessing: {video_file.name}")

        cap = cv2.VideoCapture(str(video_file))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Sample frames evenly
        frame_indices = np.linspace(0, total_frames - 1, samples_per_video, dtype=int)

        previous_context = ""
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                continue

            # Save frame
            frame_filename = f"{video_file.stem}_frame_{frame_idx:06d}.jpg"
            frame_path = output_path / "frames" / frame_filename
            cv2.imwrite(str(frame_path), frame)

            # Get Gemini analysis
            gemini_response = gemini.analyze_video_frame(str(frame_path), previous_context)
            previous_context = gemini_response[:500]  # Keep context manageable

            # Create training sample (labels would come from actual driving data)
            sample = {
                'id': len(manifest),
                'video': video_file.name,
                'frame_idx': int(frame_idx),
                'timestamp': float(frame_idx / fps),
                'image_path': f"frames/{frame_filename}",
                'gemini_response': gemini_response,
                # Placeholder labels - in real usage, these come from CAN bus / human annotation
                'steering': 0.0,
                'acceleration': 0.3,
                'brake': 0.0,
                'turn_signal': [1, 0, 0],
                'lane_change': [1, 0, 0],
                'stop': 0.0,
                'confidence': 0.8
            }

            manifest.append(sample)
            print(f"  Frame {i+1}/{samples_per_video}: {len(gemini_response)} chars")

        cap.release()

    # Save manifest
    with open(output_path / "manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nGenerated {len(manifest)} training samples")
    return manifest


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Delby Cortex Training")
    parser.add_argument('--mode', type=str, required=True,
                       choices=['wake', 'full', 'generate_data', 'all'],
                       help='Training mode')
    parser.add_argument('--data_dir', type=str, default='./cortex_data',
                       help='Data directory')
    parser.add_argument('--output_dir', type=str, default='./cortex_models',
                       help='Output directory for models')
    parser.add_argument('--video_dir', type=str, default='./videos',
                       help='Video directory for data generation')
    parser.add_argument('--api_key', type=str, default=os.environ.get('GOOGLE_API_KEY', ''),
                       help='Google API key for Gemini')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')

    args = parser.parse_args()

    if args.mode == 'generate_data':
        if not args.api_key:
            print("Error: API key required for data generation")
            return
        generate_gemini_training_data(
            video_dir=args.video_dir,
            output_dir=args.data_dir,
            api_key=args.api_key
        )

    elif args.mode == 'wake':
        train_wake_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size * 2,  # Wake model can use larger batches
            learning_rate=args.lr * 10
        )

    elif args.mode == 'full':
        train_full_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )

    elif args.mode == 'all':
        # Train both models
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE CORTEX SYSTEM")
        print("=" * 60)

        if args.api_key:
            generate_gemini_training_data(
                video_dir=args.video_dir,
                output_dir=args.data_dir,
                api_key=args.api_key
            )

        train_wake_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs // 2,
            batch_size=args.batch_size * 2,
            learning_rate=args.lr * 10
        )

        train_full_model(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )


if __name__ == "__main__":
    main()
