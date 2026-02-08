"""
Generate Research Poster for Delby Cortex
Creates publication-quality poster images with equations and diagrams
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.collections import PatchCollection
import numpy as np
from pathlib import Path

# Set up professional styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['text.usetex'] = False  # Set True if LaTeX is available

# Colors
GOOGLE_BLUE = '#4285F4'
GOOGLE_RED = '#EA4335'
GOOGLE_YELLOW = '#FBBC04'
GOOGLE_GREEN = '#34A853'
DARK_BG = '#1a1a2e'
LIGHT_TEXT = '#ffffff'
ACCENT = '#00d4ff'

def create_title_page(save_path):
    """Create title/intro page."""
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 10.5, 'DELBY CORTEX', fontsize=48, fontweight='bold',
            color=LIGHT_TEXT, ha='center', va='center')

    # Subtitle
    ax.text(8, 9.5, 'Language-Conditioned Physical Action Prediction',
            fontsize=24, color=ACCENT, ha='center', va='center', style='italic')

    ax.text(8, 8.8, 'via UNet-Transformer Architecture with Gemini 3 Conditioning',
            fontsize=18, color='#aaaaaa', ha='center', va='center')

    # Authors box
    author_box = FancyBboxPatch((3, 7.5), 10, 1, boxstyle="round,pad=0.1",
                                 facecolor='#2a2a4e', edgecolor=GOOGLE_BLUE, linewidth=2)
    ax.add_patch(author_box)
    ax.text(8, 8, 'Delby AI Research', fontsize=16, color=LIGHT_TEXT,
            ha='center', va='center', fontweight='bold')
    ax.text(8, 7.7, 'Gemini 3 Hackathon 2026', fontsize=14, color='#888888', ha='center', va='center')

    # Key insight box
    insight_box = FancyBboxPatch((1, 4.5), 14, 2.5, boxstyle="round,pad=0.2",
                                  facecolor='#0a0a1a', edgecolor=GOOGLE_GREEN, linewidth=3)
    ax.add_patch(insight_box)

    ax.text(8, 6.5, '🔑 KEY INSIGHT', fontsize=16, color=GOOGLE_GREEN,
            ha='center', va='center', fontweight='bold')

    insight_text = ("Large Language Models understand intent and context.\n"
                   "Physical models predict actions in the real world.\n"
                   "CORTEX bridges them: LLM conditioning → Physical prediction")
    ax.text(8, 5.3, insight_text, fontsize=14, color=LIGHT_TEXT,
            ha='center', va='center', linespacing=1.8)

    # The equation teaser
    ax.text(8, 3.5, r'$\mathbf{a}_t = f_\theta(\mathbf{x}_t, \mathcal{T}(\text{Gemini}_3(\mathbf{c}_t)))$',
            fontsize=22, color=ACCENT, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='#1a1a3e', edgecolor=ACCENT, linewidth=2))

    ax.text(8, 2.8, 'Action prediction conditioned on Gemini 3 text encoding',
            fontsize=12, color='#888888', ha='center', va='center', style='italic')

    # Bottom pillars
    pillars = [
        ('Semantic\nUnderstanding', GOOGLE_BLUE, 3),
        ('Transformer\nReasoning', GOOGLE_RED, 8),
        ('Physical\nPrediction', GOOGLE_GREEN, 13)
    ]

    for label, color, x in pillars:
        pillar = FancyBboxPatch((x-1.5, 0.5), 3, 1.8, boxstyle="round,pad=0.1",
                                facecolor=color, edgecolor='white', linewidth=1, alpha=0.8)
        ax.add_patch(pillar)
        ax.text(x, 1.4, label, fontsize=12, color='white', ha='center', va='center',
                fontweight='bold')

    # Arrows between pillars
    ax.annotate('', xy=(5.7, 1.4), xytext=(4.7, 1.4),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.annotate('', xy=(10.7, 1.4), xytext=(9.7, 1.4),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=DARK_BG, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Created: {save_path}")


def create_architecture_page(save_path):
    """Create architecture diagram page."""
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'ARCHITECTURE', fontsize=32, fontweight='bold',
            color=LIGHT_TEXT, ha='center', va='center')
    ax.text(8, 10.9, 'Text-Conditioned UNet with Transformer Bottleneck',
            fontsize=16, color='#aaaaaa', ha='center', va='center')

    # ========== MAIN ARCHITECTURE DIAGRAM ==========

    # Input Image (left side)
    img_box = FancyBboxPatch((0.5, 5), 2, 3, boxstyle="round,pad=0.05",
                              facecolor='#2a4a6a', edgecolor=GOOGLE_BLUE, linewidth=2)
    ax.add_patch(img_box)
    ax.text(1.5, 6.5, '📷\nInput\nFrame', fontsize=11, color=LIGHT_TEXT,
            ha='center', va='center', fontweight='bold')
    ax.text(1.5, 5.2, '[B,224,224,3]', fontsize=8, color='#888888', ha='center')

    # UNet Encoder blocks
    encoder_heights = [2.5, 2.0, 1.5, 1.0]
    encoder_x = [3.5, 4.5, 5.5, 6.5]
    for i, (h, x) in enumerate(zip(encoder_heights, encoder_x)):
        box = FancyBboxPatch((x, 6.5-h/2), 0.8, h, boxstyle="round,pad=0.02",
                              facecolor=GOOGLE_BLUE, edgecolor='white', linewidth=1, alpha=0.7+i*0.07)
        ax.add_patch(box)
        ax.text(x+0.4, 6.5, f'E{i+1}', fontsize=9, color='white', ha='center', va='center', fontweight='bold')

    ax.text(5, 4.2, 'UNet Encoder\n↓ Downsample', fontsize=10, color='#888888', ha='center')

    # TRANSFORMER BOTTLENECK (THE "U") - emphasized
    trans_box = FancyBboxPatch((7.5, 5), 3, 3, boxstyle="round,pad=0.1",
                                facecolor='#4a1a4a', edgecolor=GOOGLE_RED, linewidth=4)
    ax.add_patch(trans_box)

    ax.text(9, 7.5, '🔮 TRANSFORMER', fontsize=12, color=GOOGLE_RED,
            ha='center', va='center', fontweight='bold')
    ax.text(9, 7, 'BOTTLENECK', fontsize=12, color=GOOGLE_RED,
            ha='center', va='center', fontweight='bold')

    # Transformer internal
    ax.text(9, 6.3, 'Self-Attention', fontsize=9, color=LIGHT_TEXT, ha='center')
    ax.text(9, 5.9, '↓', fontsize=10, color=ACCENT, ha='center')
    ax.text(9, 5.5, 'Cross-Attention', fontsize=9, color=ACCENT, ha='center', fontweight='bold')
    ax.text(9, 5.1, '(to text)', fontsize=8, color='#888888', ha='center')

    # UNet Decoder blocks
    decoder_heights = [1.0, 1.5, 2.0, 2.5]
    decoder_x = [11.5, 12.5, 13.5, 14.5]
    for i, (h, x) in enumerate(zip(decoder_heights, decoder_x)):
        box = FancyBboxPatch((x, 6.5-h/2), 0.8, h, boxstyle="round,pad=0.02",
                              facecolor=GOOGLE_GREEN, edgecolor='white', linewidth=1, alpha=0.7+i*0.07)
        ax.add_patch(box)
        ax.text(x+0.4, 6.5, f'D{i+1}', fontsize=9, color='white', ha='center', va='center', fontweight='bold')

    ax.text(13, 4.2, 'UNet Decoder\n↑ Upsample', fontsize=10, color='#888888', ha='center')

    # Skip connections (curved arrows)
    for i in range(4):
        y_start = 6.5 + encoder_heights[i]/2 + 0.2
        y_end = 6.5 + decoder_heights[3-i]/2 + 0.2
        ax.annotate('', xy=(decoder_x[3-i]+0.4, y_end),
                    xytext=(encoder_x[i]+0.4, y_start),
                    arrowprops=dict(arrowstyle='->', color='#666666', lw=1,
                                   connectionstyle='arc3,rad=-0.3'))
    ax.text(9, 8.5, 'Skip Connections', fontsize=9, color='#666666', ha='center')

    # ========== GEMINI 3 TEXT CONDITIONING (below) ==========

    gemini_box = FancyBboxPatch((1, 1), 6, 2.5, boxstyle="round,pad=0.1",
                                 facecolor='#1a3a5a', edgecolor=GOOGLE_YELLOW, linewidth=3)
    ax.add_patch(gemini_box)

    ax.text(4, 3.1, '✨ GEMINI 3 CONDITIONING', fontsize=12, color=GOOGLE_YELLOW,
            ha='center', va='center', fontweight='bold')
    ax.text(4, 2.5, 'Context → Gemini 3 → Text Embedding', fontsize=10,
            color=LIGHT_TEXT, ha='center')
    ax.text(4, 2.0, '[B, seq_len, 512]', fontsize=9, color='#888888', ha='center')
    ax.text(4, 1.4, '"Slow down, pedestrian crossing ahead"', fontsize=9,
            color='#aaaaaa', ha='center', style='italic')

    # Arrow from Gemini to Transformer
    ax.annotate('', xy=(9, 5), xytext=(6, 2.5),
                arrowprops=dict(arrowstyle='->', color=GOOGLE_YELLOW, lw=3,
                               connectionstyle='arc3,rad=0.2'))
    ax.text(7, 3.5, 'Cross\nAttention', fontsize=9, color=GOOGLE_YELLOW,
            ha='center', rotation=30)

    # ========== OUTPUT HEADS (right side) ==========

    output_box = FancyBboxPatch((9, 0.5), 6.5, 3),
    ax.add_patch(FancyBboxPatch((9, 0.8), 6.5, 2.7, boxstyle="round,pad=0.1",
                                facecolor='#1a4a3a', edgecolor=GOOGLE_GREEN, linewidth=2))

    ax.text(12.25, 3.1, 'ACTION HEADS', fontsize=11, color=GOOGLE_GREEN,
            ha='center', va='center', fontweight='bold')

    outputs = ['Steering [-1,1]', 'Acceleration [0,1]', 'Brake [0,1]',
               'Turn Signal', 'Lane Change', 'Stop Prob']
    for i, out in enumerate(outputs):
        x = 9.5 + (i % 3) * 2.2
        y = 2.3 if i < 3 else 1.3
        ax.text(x, y, f'• {out}', fontsize=8, color=LIGHT_TEXT, ha='left')

    # Flow arrows
    ax.annotate('', xy=(3.3, 6.5), xytext=(2.5, 6.5),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.annotate('', xy=(7.5, 6.5), xytext=(7.1, 6.5),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.annotate('', xy=(11.3, 6.5), xytext=(10.5, 6.5),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=DARK_BG, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Created: {save_path}")


def create_equations_page(save_path):
    """Create mathematical formulation page."""
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'MATHEMATICAL FORMULATION', fontsize=28, fontweight='bold',
            color=LIGHT_TEXT, ha='center', va='center')

    # ========== Core Equations ==========

    y_pos = 10.2

    # Equation 1: Overall model
    eq_box1 = FancyBboxPatch((1, y_pos-0.8), 14, 1.4, boxstyle="round,pad=0.1",
                              facecolor='#1a1a3e', edgecolor=GOOGLE_BLUE, linewidth=2)
    ax.add_patch(eq_box1)
    ax.text(1.5, y_pos, '1. Action Prediction Model:', fontsize=12, color=GOOGLE_BLUE,
            fontweight='bold')
    ax.text(8, y_pos-0.4, r'$\mathbf{a}_t = \mathcal{F}_\theta(\mathbf{I}_t, \mathcal{E}(\mathcal{G}(\mathbf{c}_t)))$',
            fontsize=18, color=LIGHT_TEXT, ha='center')

    y_pos -= 2.0

    # Equation 2: Text encoding
    eq_box2 = FancyBboxPatch((1, y_pos-0.8), 14, 1.4, boxstyle="round,pad=0.1",
                              facecolor='#1a1a3e', edgecolor=GOOGLE_YELLOW, linewidth=2)
    ax.add_patch(eq_box2)
    ax.text(1.5, y_pos, '2. Gemini 3 Text Encoding:', fontsize=12, color=GOOGLE_YELLOW,
            fontweight='bold')
    ax.text(8, y_pos-0.4, r'$\mathbf{T} = \mathcal{E}(\mathcal{G}(\mathbf{c}_t)) \in \mathbb{R}^{L \times d}$',
            fontsize=18, color=LIGHT_TEXT, ha='center')

    y_pos -= 2.0

    # Equation 3: Cross attention
    eq_box3 = FancyBboxPatch((1, y_pos-0.8), 14, 1.4, boxstyle="round,pad=0.1",
                              facecolor='#1a1a3e', edgecolor=GOOGLE_RED, linewidth=2)
    ax.add_patch(eq_box3)
    ax.text(1.5, y_pos, '3. Cross-Attention at Bottleneck:', fontsize=12, color=GOOGLE_RED,
            fontweight='bold')
    ax.text(8, y_pos-0.4, r'$\mathbf{Z} = \text{softmax}\left(\frac{\mathbf{Q}_s \mathbf{K}_t^\top}{\sqrt{d_k}}\right)\mathbf{V}_t + \mathbf{Z}_s$',
            fontsize=16, color=LIGHT_TEXT, ha='center')

    y_pos -= 2.0

    # Equation 4: Wake model
    eq_box4 = FancyBboxPatch((1, y_pos-0.8), 14, 1.4, boxstyle="round,pad=0.1",
                              facecolor='#1a1a3e', edgecolor=GOOGLE_GREEN, linewidth=2)
    ax.add_patch(eq_box4)
    ax.text(1.5, y_pos, '4. Wake Model Decision:', fontsize=12, color=GOOGLE_GREEN,
            fontweight='bold')
    ax.text(8, y_pos-0.4, r'$p_{\text{wake}} = \sigma(\mathbf{W}_w[\mathbf{h}_I; \mathbf{h}_T] + b_w)$',
            fontsize=18, color=LIGHT_TEXT, ha='center')

    y_pos -= 2.0

    # Legend box
    legend_box = FancyBboxPatch((1, 0.5), 14, 2.8, boxstyle="round,pad=0.1",
                                 facecolor='#0a0a1a', edgecolor='#444444', linewidth=1)
    ax.add_patch(legend_box)

    ax.text(8, 3, 'NOTATION', fontsize=14, color=LIGHT_TEXT, ha='center', fontweight='bold')

    notation = [
        (r'$\mathbf{I}_t$', 'Input image at time t'),
        (r'$\mathbf{c}_t$', 'Context (scene description)'),
        (r'$\mathcal{G}$', 'Gemini 3 Flash Preview'),
        (r'$\mathcal{E}$', 'Text encoder (learned)'),
        (r'$\mathbf{Q}_s, \mathbf{K}_t, \mathbf{V}_t$', 'Query (spatial), Key/Value (text)'),
        (r'$\mathbf{a}_t$', 'Action vector [steering, accel, brake, ...]'),
    ]

    for i, (sym, desc) in enumerate(notation):
        col = i % 2
        row = i // 2
        x = 2 + col * 7
        y = 2.4 - row * 0.6
        ax.text(x, y, f'{sym}  :  {desc}', fontsize=10, color='#cccccc')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=DARK_BG, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Created: {save_path}")


def create_novelty_page(save_path):
    """Create novelty and contributions page."""
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'KEY CONTRIBUTIONS & NOVELTY', fontsize=28, fontweight='bold',
            color=LIGHT_TEXT, ha='center', va='center')

    # ========== Novelty Points ==========

    novelties = [
        {
            'title': '1. LLM-CONDITIONED PHYSICAL MODELS',
            'color': GOOGLE_BLUE,
            'icon': '🧠',
            'points': [
                'First architecture using Gemini 3 to condition action prediction',
                'Semantic understanding → Physical control signals',
                'Bridges the "internet knowledge" to real-world actions'
            ]
        },
        {
            'title': '2. TRANSFORMER AT THE BOTTLENECK',
            'color': GOOGLE_RED,
            'icon': '⚡',
            'points': [
                'Cross-attention enables reasoning about text in spatial context',
                'Preserves UNet\'s spatial precision while adding semantic reasoning',
                'The "U" becomes a reasoning engine, not just a bottleneck'
            ]
        },
        {
            'title': '3. HIERARCHICAL WAKE MODEL',
            'color': GOOGLE_GREEN,
            'icon': '🎯',
            'points': [
                'Lightweight sentinel decides when full model is needed',
                'Reduces inference cost by 60-80% for simple scenarios',
                'Risk-aware: Always wakes full model for dangerous situations'
            ]
        },
        {
            'title': '4. FOUNDATION FOR PHYSICAL AI INTERNET',
            'color': GOOGLE_YELLOW,
            'icon': '🌐',
            'points': [
                'Enables knowledge transfer via language between physical systems',
                'Robots/vehicles can share behaviors through semantic descriptions',
                'Scales internet knowledge to embodied AI'
            ]
        }
    ]

    y_start = 10.0
    for i, nov in enumerate(novelties):
        y = y_start - i * 2.4

        # Box
        box = FancyBboxPatch((0.5, y-1.0), 15, 2.0, boxstyle="round,pad=0.1",
                              facecolor='#1a1a3e', edgecolor=nov['color'], linewidth=3)
        ax.add_patch(box)

        # Title with icon
        ax.text(1, y+0.6, f"{nov['icon']} {nov['title']}", fontsize=14,
                color=nov['color'], fontweight='bold')

        # Points
        for j, point in enumerate(nov['points']):
            ax.text(1.5, y+0.1-j*0.35, f"• {point}", fontsize=10, color=LIGHT_TEXT)

    # Comparison box at bottom
    comp_box = FancyBboxPatch((0.5, 0.3), 15, 1.5, boxstyle="round,pad=0.1",
                               facecolor='#0a0a1a', edgecolor=ACCENT, linewidth=2)
    ax.add_patch(comp_box)

    ax.text(8, 1.5, 'vs. Prior Work', fontsize=12, color=ACCENT, ha='center', fontweight='bold')
    ax.text(4, 1.0, 'End-to-end driving: No semantic reasoning', fontsize=9, color='#888888', ha='center')
    ax.text(12, 1.0, 'CORTEX: LLM conditions physical prediction', fontsize=9, color=LIGHT_TEXT, ha='center')
    ax.text(4, 0.6, 'VLMs for driving: Text output only', fontsize=9, color='#888888', ha='center')
    ax.text(12, 0.6, 'CORTEX: Direct action prediction', fontsize=9, color=LIGHT_TEXT, ha='center')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=DARK_BG, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Created: {save_path}")


def create_implementation_page(save_path):
    """Create implementation details page."""
    fig, ax = plt.subplots(figsize=(16, 12))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'IMPLEMENTATION', fontsize=28, fontweight='bold',
            color=LIGHT_TEXT, ha='center', va='center')

    # ========== Model Specs ==========

    # Full Model specs
    spec_box1 = FancyBboxPatch((0.5, 7.5), 7, 3.5, boxstyle="round,pad=0.1",
                                facecolor='#1a1a3e', edgecolor=GOOGLE_BLUE, linewidth=2)
    ax.add_patch(spec_box1)

    ax.text(4, 10.6, '🔷 CortexUNet (Full Model)', fontsize=14, color=GOOGLE_BLUE,
            ha='center', fontweight='bold')

    specs1 = [
        'Input: 224×224×3 RGB',
        'Encoder: [64, 128, 256, 512] filters',
        'Transformer: 4 layers, 8 heads',
        'Embedding dim: 512',
        'Parameters: ~45M',
        'Latency: ~50ms (GPU)'
    ]
    for i, spec in enumerate(specs1):
        ax.text(1, 10.0-i*0.5, f'• {spec}', fontsize=10, color=LIGHT_TEXT)

    # Wake Model specs
    spec_box2 = FancyBboxPatch((8.5, 7.5), 7, 3.5, boxstyle="round,pad=0.1",
                                facecolor='#1a1a3e', edgecolor=GOOGLE_GREEN, linewidth=2)
    ax.add_patch(spec_box2)

    ax.text(12, 10.6, '🟢 CortexWake (Sentinel)', fontsize=14, color=GOOGLE_GREEN,
            ha='center', fontweight='bold')

    specs2 = [
        'MobileNet-style encoder',
        'Bidirectional LSTM for text',
        'Embedding dim: 128',
        'Parameters: ~2M',
        'Latency: ~5ms (GPU)',
        'Decides: wake_prob, risk, complexity'
    ]
    for i, spec in enumerate(specs2):
        ax.text(9, 10.0-i*0.5, f'• {spec}', fontsize=10, color=LIGHT_TEXT)

    # ========== Training Pipeline ==========

    train_box = FancyBboxPatch((0.5, 4), 15, 3, boxstyle="round,pad=0.1",
                                facecolor='#1a1a3e', edgecolor=GOOGLE_YELLOW, linewidth=2)
    ax.add_patch(train_box)

    ax.text(8, 6.6, '⚙️ TRAINING PIPELINE', fontsize=14, color=GOOGLE_YELLOW,
            ha='center', fontweight='bold')

    # Pipeline flow
    pipeline_steps = [
        ('Video\nFrames', 1.5),
        ('Gemini 3\nAnalysis', 4.5),
        ('Tokenize\nText', 7.5),
        ('Train\nModels', 10.5),
        ('Validate\n& Save', 13.5)
    ]

    for i, (step, x) in enumerate(pipeline_steps):
        box = FancyBboxPatch((x-0.8, 4.8), 1.6, 1.2, boxstyle="round,pad=0.05",
                              facecolor=GOOGLE_YELLOW, edgecolor='white', linewidth=1, alpha=0.7)
        ax.add_patch(box)
        ax.text(x, 5.4, step, fontsize=9, color='black', ha='center', va='center', fontweight='bold')

        if i < len(pipeline_steps) - 1:
            ax.annotate('', xy=(pipeline_steps[i+1][1]-1, 5.4), xytext=(x+0.9, 5.4),
                       arrowprops=dict(arrowstyle='->', color='white', lw=2))

    ax.text(8, 4.3, 'AdamW optimizer | Cosine LR schedule | Mixed precision (FP16)',
            fontsize=10, color='#888888', ha='center')

    # ========== Code snippet ==========

    code_box = FancyBboxPatch((0.5, 0.5), 15, 3, boxstyle="round,pad=0.1",
                               facecolor='#0a0a1a', edgecolor='#444444', linewidth=1)
    ax.add_patch(code_box)

    ax.text(8, 3.2, '💻 USAGE', fontsize=12, color=ACCENT, ha='center', fontweight='bold')

    code = '''# Training
python cortex_train.py --mode full --epochs 100 --batch_size 16

# Inference
python cortex_inference.py --mode video --input drive.mp4 --output annotated.mp4

# Real-time
python cortex_inference.py --mode realtime --input 0 --wake_threshold 0.5'''

    ax.text(1, 2.7, code, fontsize=9, color=LIGHT_TEXT, family='monospace',
            verticalalignment='top')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=DARK_BG, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    print(f"Created: {save_path}")


def create_pdf(image_paths, output_pdf):
    """Combine images into PDF."""
    from PIL import Image

    images = [Image.open(p).convert('RGB') for p in image_paths]
    images[0].save(output_pdf, save_all=True, append_images=images[1:])
    print(f"\n✅ Created PDF: {output_pdf}")


def main():
    output_dir = Path(__file__).parent

    print("Generating Delby Cortex Research Poster...")
    print("=" * 50)

    # Generate all pages
    pages = []

    p1 = output_dir / "poster_1_title.png"
    create_title_page(p1)
    pages.append(p1)

    p2 = output_dir / "poster_2_architecture.png"
    create_architecture_page(p2)
    pages.append(p2)

    p3 = output_dir / "poster_3_equations.png"
    create_equations_page(p3)
    pages.append(p3)

    p4 = output_dir / "poster_4_novelty.png"
    create_novelty_page(p4)
    pages.append(p4)

    p5 = output_dir / "poster_5_implementation.png"
    create_implementation_page(p5)
    pages.append(p5)

    # Create PDF
    pdf_path = output_dir / "delby_cortex_research_poster.pdf"
    create_pdf(pages, pdf_path)

    print("\nGenerated files:")
    for p in pages:
        print(f"  - {p.name}")
    print(f"  - {pdf_path.name}")


if __name__ == "__main__":
    main()
