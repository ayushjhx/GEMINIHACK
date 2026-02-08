"""
Delby Cortex: Text-Conditioned UNet with Transformer Bottleneck
================================================================
A neural architecture that uses Gemini 3's language understanding to condition
physical action prediction models for autonomous driving.

Architecture:
- UNet encoder-decoder with skip connections for spatial understanding
- Transformer at the bottleneck (the "U") for reasoning
- Text conditioning from Gemini 3 responses via cross-attention
- Wake model (sentinel) for efficient inference routing

This represents a foundation for "Physical AI Internet" - using LLMs to bridge
the semantic internet with physical world understanding.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
import google.generativeai as genai


# ============================================================================
# TEXT ENCODER - Processes Gemini 3 responses into conditioning vectors
# ============================================================================

class TextEncoder(layers.Layer):
    """Encodes Gemini 3 text responses into conditioning embeddings."""

    def __init__(self, embed_dim: int = 512, max_length: int = 256, vocab_size: int = 10000, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.vocab_size = vocab_size

        # Text embedding layers
        self.token_embedding = layers.Embedding(vocab_size, embed_dim)
        self.position_embedding = layers.Embedding(max_length, embed_dim)

        # Transformer encoder for text
        self.text_transformer = layers.MultiHeadAttention(
            num_heads=8, key_dim=embed_dim // 8, dropout=0.1
        )
        self.text_norm = layers.LayerNormalization()
        self.text_ffn = keras.Sequential([
            layers.Dense(embed_dim * 4, activation='gelu'),
            layers.Dropout(0.1),
            layers.Dense(embed_dim)
        ])
        self.ffn_norm = layers.LayerNormalization()

        # Project to conditioning dimension
        self.condition_proj = layers.Dense(embed_dim)

    def call(self, token_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        """
        Args:
            token_ids: [batch, seq_len] integer token IDs
        Returns:
            text_embedding: [batch, seq_len, embed_dim] conditioning vectors
        """
        seq_len = tf.shape(token_ids)[1]
        positions = tf.range(seq_len)

        # Embed tokens and positions
        x = self.token_embedding(token_ids) + self.position_embedding(positions)

        # Self-attention
        attn_out = self.text_transformer(x, x, training=training)
        x = self.text_norm(x + attn_out)

        # FFN
        ffn_out = self.text_ffn(x, training=training)
        x = self.ffn_norm(x + ffn_out)

        # Project to conditioning space
        return self.condition_proj(x)


# ============================================================================
# UNET ENCODER BLOCK
# ============================================================================

class UNetEncoderBlock(layers.Layer):
    """Downsampling block for UNet encoder."""

    def __init__(self, filters: int, kernel_size: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

        self.conv1 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn2 = layers.BatchNormalization()
        self.pool = layers.MaxPooling2D(pool_size=(2, 2))
        self.dropout = layers.Dropout(0.1)

    def call(self, x: tf.Tensor, training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        """Returns (pooled_output, skip_connection)"""
        # First conv block
        h = self.conv1(x)
        h = self.bn1(h, training=training)
        h = tf.nn.gelu(h)

        # Second conv block
        h = self.conv2(h)
        h = self.bn2(h, training=training)
        h = tf.nn.gelu(h)

        # Skip connection before pooling
        skip = h

        # Downsample
        h = self.pool(h)
        h = self.dropout(h, training=training)

        return h, skip


# ============================================================================
# UNET DECODER BLOCK
# ============================================================================

class UNetDecoderBlock(layers.Layer):
    """Upsampling block for UNet decoder with skip connections."""

    def __init__(self, filters: int, kernel_size: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

        self.upsample = layers.Conv2DTranspose(filters, 2, strides=2, padding='same')
        self.conv1 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn2 = layers.BatchNormalization()
        self.dropout = layers.Dropout(0.1)

    def call(self, x: tf.Tensor, skip: tf.Tensor, training: bool = False) -> tf.Tensor:
        """
        Args:
            x: Input from previous decoder layer
            skip: Skip connection from encoder
        """
        # Upsample
        h = self.upsample(x)

        # Concatenate with skip connection
        h = tf.concat([h, skip], axis=-1)

        # Conv blocks
        h = self.conv1(h)
        h = self.bn1(h, training=training)
        h = tf.nn.gelu(h)

        h = self.conv2(h)
        h = self.bn2(h, training=training)
        h = tf.nn.gelu(h)

        h = self.dropout(h, training=training)

        return h


# ============================================================================
# TRANSFORMER BOTTLENECK - The "U" with cross-attention to text
# ============================================================================

class TransformerBottleneck(layers.Layer):
    """
    Transformer at the bottleneck of UNet.
    Uses cross-attention to condition on Gemini 3 text embeddings.
    """

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, num_layers: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        # Flatten spatial features to sequence
        self.spatial_proj = layers.Dense(embed_dim)

        # Positional embedding for spatial tokens
        self.pos_embed = None  # Will be created in build

        # Transformer layers with cross-attention
        self.self_attns = []
        self.cross_attns = []
        self.ffns = []
        self.norms = []

        for _ in range(num_layers):
            self.self_attns.append(
                layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=0.1)
            )
            self.cross_attns.append(
                layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=0.1)
            )
            self.ffns.append(keras.Sequential([
                layers.Dense(embed_dim * 4, activation='gelu'),
                layers.Dropout(0.1),
                layers.Dense(embed_dim)
            ]))
            self.norms.append([
                layers.LayerNormalization(),
                layers.LayerNormalization(),
                layers.LayerNormalization()
            ])

        # Output projection back to spatial
        self.output_proj = layers.Dense(embed_dim)

    def build(self, input_shape):
        # Create learnable positional embeddings
        # input_shape is [batch, h, w, c]
        h, w = input_shape[1], input_shape[2]
        self.pos_embed = self.add_weight(
            name='pos_embed',
            shape=(1, h * w, self.embed_dim),
            initializer='random_normal',
            trainable=True
        )
        super().build(input_shape)

    def call(self, spatial_features: tf.Tensor, text_embedding: tf.Tensor,
             training: bool = False) -> tf.Tensor:
        """
        Args:
            spatial_features: [batch, h, w, channels] from UNet encoder
            text_embedding: [batch, seq_len, embed_dim] from Gemini text encoder
        Returns:
            conditioned_features: [batch, h, w, channels]
        """
        batch_size = tf.shape(spatial_features)[0]
        h, w = tf.shape(spatial_features)[1], tf.shape(spatial_features)[2]

        # Flatten spatial to sequence: [batch, h*w, channels]
        x = tf.reshape(spatial_features, [batch_size, -1, spatial_features.shape[-1]])

        # Project to embed_dim and add positional embedding
        x = self.spatial_proj(x)
        x = x + self.pos_embed

        # Transformer layers with cross-attention to text
        for i in range(self.num_layers):
            # Self-attention on spatial features
            self_attn_out = self.self_attns[i](x, x, training=training)
            x = self.norms[i][0](x + self_attn_out)

            # Cross-attention to Gemini text conditioning
            cross_attn_out = self.cross_attns[i](x, text_embedding, training=training)
            x = self.norms[i][1](x + cross_attn_out)

            # FFN
            ffn_out = self.ffns[i](x, training=training)
            x = self.norms[i][2](x + ffn_out)

        # Project back and reshape to spatial
        x = self.output_proj(x)
        x = tf.reshape(x, [batch_size, h, w, self.embed_dim])

        return x


# ============================================================================
# MAIN MODEL: Text-Conditioned UNet with Transformer
# ============================================================================

class CortexUNet(Model):
    """
    Delby Cortex: Text-Conditioned UNet with Transformer Bottleneck

    Uses Gemini 3 language understanding to condition physical action predictions.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_actions: int = 6,  # steering, accel, brake, turn_signal, lane_change, stop
        embed_dim: int = 512,
        encoder_filters: List[int] = [64, 128, 256, 512],
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        vocab_size: int = 10000,
        max_text_length: int = 256,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_actions = num_actions
        self.embed_dim = embed_dim

        # Text encoder for Gemini responses
        self.text_encoder = TextEncoder(
            embed_dim=embed_dim,
            max_length=max_text_length,
            vocab_size=vocab_size
        )

        # UNet Encoder
        self.encoder_blocks = []
        for filters in encoder_filters:
            self.encoder_blocks.append(UNetEncoderBlock(filters))

        # Transformer Bottleneck (the "U")
        self.transformer_bottleneck = TransformerBottleneck(
            embed_dim=embed_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers
        )

        # Bridge to decoder
        self.bridge_conv = layers.Conv2D(embed_dim, 3, padding='same')
        self.bridge_bn = layers.BatchNormalization()

        # UNet Decoder
        self.decoder_blocks = []
        for filters in reversed(encoder_filters):
            self.decoder_blocks.append(UNetDecoderBlock(filters))

        # Action prediction heads
        self.global_pool = layers.GlobalAveragePooling2D()
        self.action_dense1 = layers.Dense(256, activation='gelu')
        self.action_dropout = layers.Dropout(0.2)
        self.action_dense2 = layers.Dense(128, activation='gelu')

        # Output heads for different action types
        self.steering_head = layers.Dense(1, name='steering')  # Continuous [-1, 1]
        self.acceleration_head = layers.Dense(1, activation='sigmoid', name='acceleration')  # [0, 1]
        self.brake_head = layers.Dense(1, activation='sigmoid', name='brake')  # [0, 1]
        self.turn_signal_head = layers.Dense(3, activation='softmax', name='turn_signal')  # none/left/right
        self.lane_change_head = layers.Dense(3, activation='softmax', name='lane_change')  # none/left/right
        self.stop_head = layers.Dense(1, activation='sigmoid', name='stop')  # probability

        # Confidence head
        self.confidence_head = layers.Dense(1, activation='sigmoid', name='confidence')

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> Dict[str, tf.Tensor]:
        """
        Args:
            inputs: {
                'image': [batch, h, w, 3] - visual input
                'text_tokens': [batch, seq_len] - tokenized Gemini response
            }
        Returns:
            Dictionary of action predictions
        """
        image = inputs['image']
        text_tokens = inputs['text_tokens']

        # Encode Gemini text response
        text_embedding = self.text_encoder(text_tokens, training=training)

        # UNet Encoder - collect skip connections
        skips = []
        x = image
        for encoder_block in self.encoder_blocks:
            x, skip = encoder_block(x, training=training)
            skips.append(skip)

        # Bridge
        x = self.bridge_conv(x)
        x = self.bridge_bn(x, training=training)
        x = tf.nn.gelu(x)

        # Transformer Bottleneck with text conditioning
        x = self.transformer_bottleneck(x, text_embedding, training=training)

        # UNet Decoder with skip connections
        for i, decoder_block in enumerate(self.decoder_blocks):
            skip = skips[-(i + 1)]
            x = decoder_block(x, skip, training=training)

        # Global features for action prediction
        features = self.global_pool(x)
        features = self.action_dense1(features)
        features = self.action_dropout(features, training=training)
        features = self.action_dense2(features)

        # Predict actions
        return {
            'steering': self.steering_head(features),
            'acceleration': self.acceleration_head(features),
            'brake': self.brake_head(features),
            'turn_signal': self.turn_signal_head(features),
            'lane_change': self.lane_change_head(features),
            'stop': self.stop_head(features),
            'confidence': self.confidence_head(features)
        }


# ============================================================================
# WAKE MODEL (Sentinel) - Decides when to invoke the full model
# ============================================================================

class CortexWakeModel(Model):
    """
    Lightweight sentinel model that analyzes Gemini's response to decide
    if the full CortexUNet is needed, or if a simpler prediction suffices.

    This enables efficient inference by only waking the heavy model when needed.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        vocab_size: int = 10000,
        max_text_length: int = 256,
        num_simple_actions: int = 4,  # basic: forward, slow, stop, turn
        **kwargs
    ):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim

        # Lightweight text encoder
        self.token_embed = layers.Embedding(vocab_size, embed_dim)
        self.text_lstm = layers.Bidirectional(layers.LSTM(embed_dim // 2, return_sequences=False))

        # Lightweight image encoder (MobileNet-style)
        self.image_conv1 = layers.SeparableConv2D(32, 3, strides=2, padding='same', activation='relu')
        self.image_conv2 = layers.SeparableConv2D(64, 3, strides=2, padding='same', activation='relu')
        self.image_conv3 = layers.SeparableConv2D(128, 3, strides=2, padding='same', activation='relu')
        self.image_pool = layers.GlobalAveragePooling2D()
        self.image_dense = layers.Dense(embed_dim, activation='relu')

        # Fusion and decision
        self.fusion = layers.Dense(embed_dim, activation='relu')
        self.dropout = layers.Dropout(0.2)

        # Wake decision: should we invoke the full model?
        self.wake_decision = layers.Dense(1, activation='sigmoid', name='wake_probability')

        # Complexity estimation: how complex is this scenario?
        self.complexity_score = layers.Dense(1, activation='sigmoid', name='complexity')

        # Simple action prediction (used when full model is NOT woken)
        self.simple_action = layers.Dense(num_simple_actions, activation='softmax', name='simple_action')

        # Risk assessment
        self.risk_score = layers.Dense(1, activation='sigmoid', name='risk')

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> Dict[str, tf.Tensor]:
        """
        Args:
            inputs: {
                'image': [batch, h, w, 3]
                'text_tokens': [batch, seq_len]
            }
        Returns:
            {
                'wake_probability': probability that full model is needed
                'complexity': estimated scenario complexity
                'simple_action': simple action prediction if full model not needed
                'risk': risk assessment score
            }
        """
        image = inputs['image']
        text_tokens = inputs['text_tokens']

        # Encode text (lightweight)
        text_embed = self.token_embed(text_tokens)
        text_features = self.text_lstm(text_embed)

        # Encode image (lightweight)
        img = self.image_conv1(image)
        img = self.image_conv2(img)
        img = self.image_conv3(img)
        img_features = self.image_pool(img)
        img_features = self.image_dense(img_features)

        # Fuse modalities
        combined = tf.concat([text_features, img_features], axis=-1)
        fused = self.fusion(combined)
        fused = self.dropout(fused, training=training)

        return {
            'wake_probability': self.wake_decision(fused),
            'complexity': self.complexity_score(fused),
            'simple_action': self.simple_action(fused),
            'risk': self.risk_score(fused)
        }


# ============================================================================
# GEMINI 3 INTERFACE
# ============================================================================

class GeminiConditioner:
    """Interface to Gemini 3 for generating conditioning text."""

    ANALYSIS_PROMPT = """Analyze this driving scenario and predict the vehicle's behavior.

Context: {context}

Provide a structured analysis:
1. SITUATION: Describe what's happening (traffic, obstacles, road conditions)
2. INTENT: What should the vehicle do? (continue, slow, stop, turn, lane change)
3. RISK: Rate the risk level (low/medium/high) and explain why
4. ACTION: Specific recommended actions (steering direction, speed adjustment)
5. REASONING: Explain the causal chain - why this action is appropriate

Be concise but precise. Focus on actionable predictions."""

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-3-flash-preview")

    def get_conditioning(self, context: str, image_description: str = "") -> str:
        """Get Gemini 3's analysis for conditioning the model."""
        prompt = self.ANALYSIS_PROMPT.format(
            context=f"{context}\n\nVisual: {image_description}" if image_description else context
        )

        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=500
                )
            )
            return response.text
        except Exception as e:
            return f"Error getting Gemini response: {e}"

    def analyze_video_frame(self, frame_path: str, previous_context: str = "") -> str:
        """Analyze a video frame with Gemini 3's vision capabilities."""
        try:
            import PIL.Image
            image = PIL.Image.open(frame_path)

            prompt = f"""Analyze this driving scene frame.

Previous context: {previous_context if previous_context else 'Starting analysis'}

Describe:
1. Road type and conditions
2. Traffic (vehicles, pedestrians, obstacles)
3. Any hazards or risks
4. Recommended vehicle action
5. Confidence in recommendation (high/medium/low)

Be specific about positions (left, right, ahead, behind) and distances."""

            response = self.model.generate_content(
                [prompt, image],
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=400
                )
            )
            return response.text
        except Exception as e:
            return f"Error analyzing frame: {e}"


# ============================================================================
# TOKENIZER (Simple word-level for demonstration)
# ============================================================================

class SimpleTokenizer:
    """Simple tokenizer for Gemini responses."""

    def __init__(self, vocab_size: int = 10000, max_length: int = 256):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.word_to_id = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.id_to_word = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        self.next_id = 4

    def fit(self, texts: List[str]):
        """Build vocabulary from texts."""
        word_counts = {}
        for text in texts:
            for word in text.lower().split():
                word_counts[word] = word_counts.get(word, 0) + 1

        # Sort by frequency and take top vocab_size - 4 words
        sorted_words = sorted(word_counts.items(), key=lambda x: -x[1])
        for word, _ in sorted_words[:self.vocab_size - 4]:
            if word not in self.word_to_id:
                self.word_to_id[word] = self.next_id
                self.id_to_word[self.next_id] = word
                self.next_id += 1

    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs."""
        tokens = [self.word_to_id.get('<START>')]
        for word in text.lower().split():
            token_id = self.word_to_id.get(word, self.word_to_id['<UNK>'])
            tokens.append(token_id)
        tokens.append(self.word_to_id.get('<END>'))

        # Pad or truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            tokens = tokens + [0] * (self.max_length - len(tokens))

        return tokens

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode multiple texts."""
        return np.array([self.encode(text) for text in texts])

    def save(self, path: str):
        """Save tokenizer vocabulary."""
        with open(path, 'w') as f:
            json.dump({'word_to_id': self.word_to_id, 'id_to_word': self.id_to_word}, f)

    def load(self, path: str):
        """Load tokenizer vocabulary."""
        with open(path, 'r') as f:
            data = json.load(f)
            self.word_to_id = data['word_to_id']
            self.id_to_word = {int(k): v for k, v in data['id_to_word'].items()}
            self.next_id = max(self.id_to_word.keys()) + 1


# ============================================================================
# COMBINED CORTEX SYSTEM
# ============================================================================

class DelbyCortex:
    """
    Complete Delby Cortex system combining:
    - Gemini 3 for semantic understanding
    - Wake model for efficient routing
    - Full UNet-Transformer for complex predictions
    """

    def __init__(
        self,
        api_key: str,
        wake_model: Optional[CortexWakeModel] = None,
        full_model: Optional[CortexUNet] = None,
        tokenizer: Optional[SimpleTokenizer] = None,
        wake_threshold: float = 0.5
    ):
        self.gemini = GeminiConditioner(api_key)
        self.wake_model = wake_model or CortexWakeModel()
        self.full_model = full_model or CortexUNet()
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.wake_threshold = wake_threshold

    def predict(self, image: np.ndarray, context: str = "") -> Dict:
        """
        Full inference pipeline:
        1. Get Gemini 3 conditioning
        2. Run wake model to decide routing
        3. Either return simple prediction or run full model
        """
        # Get Gemini's analysis
        gemini_response = self.gemini.get_conditioning(context)
        text_tokens = self.tokenizer.encode_batch([gemini_response])

        # Prepare inputs
        image_batch = np.expand_dims(image, 0)
        inputs = {
            'image': tf.constant(image_batch, dtype=tf.float32),
            'text_tokens': tf.constant(text_tokens, dtype=tf.int32)
        }

        # Run wake model
        wake_output = self.wake_model(inputs, training=False)
        wake_prob = float(wake_output['wake_probability'][0, 0])
        complexity = float(wake_output['complexity'][0, 0])
        risk = float(wake_output['risk'][0, 0])

        result = {
            'gemini_analysis': gemini_response,
            'wake_probability': wake_prob,
            'complexity': complexity,
            'risk': risk,
            'used_full_model': False
        }

        if wake_prob > self.wake_threshold or risk > 0.7:
            # Complex scenario - use full model
            full_output = self.full_model(inputs, training=False)
            result['used_full_model'] = True
            result['steering'] = float(full_output['steering'][0, 0])
            result['acceleration'] = float(full_output['acceleration'][0, 0])
            result['brake'] = float(full_output['brake'][0, 0])
            result['turn_signal'] = full_output['turn_signal'][0].numpy().tolist()
            result['lane_change'] = full_output['lane_change'][0].numpy().tolist()
            result['stop'] = float(full_output['stop'][0, 0])
            result['confidence'] = float(full_output['confidence'][0, 0])
        else:
            # Simple scenario - use wake model's simple prediction
            simple_action = wake_output['simple_action'][0].numpy()
            action_names = ['forward', 'slow', 'stop', 'turn']
            result['simple_action'] = action_names[np.argmax(simple_action)]
            result['simple_action_probs'] = simple_action.tolist()

        return result


if __name__ == "__main__":
    # Quick test
    print("Delby Cortex Model Architecture Test")
    print("=" * 50)

    # Create models
    wake_model = CortexWakeModel()
    full_model = CortexUNet()

    # Test inputs
    batch_size = 2
    test_image = tf.random.normal([batch_size, 224, 224, 3])
    test_tokens = tf.random.uniform([batch_size, 256], minval=0, maxval=1000, dtype=tf.int32)

    inputs = {'image': test_image, 'text_tokens': test_tokens}

    # Test wake model
    print("\nWake Model Output:")
    wake_out = wake_model(inputs)
    for k, v in wake_out.items():
        print(f"  {k}: {v.shape}")

    # Test full model
    print("\nFull CortexUNet Output:")
    full_out = full_model(inputs)
    for k, v in full_out.items():
        print(f"  {k}: {v.shape}")

    # Model summaries
    print(f"\nWake Model Parameters: {wake_model.count_params():,}")
    print(f"Full Model Parameters: {full_model.count_params():,}")
