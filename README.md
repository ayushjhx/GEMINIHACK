# Delby Intelligence Platform

**The Internet for Physical AI**

Delby is building the data infrastructure layer for the physical AI revolution. Self-driving trucks, autonomous robots, and intelligent vehicles all face the same bottleneck: high-quality, labeled training data from the real world. Delby solves this by capturing, processing, and enriching multi-modal driving data — fusing camera feeds, object trajectories, speed telemetry, and raw trucker audio — into structured, labeled intelligence that powers the next generation of autonomous systems.

Every insight, every prediction, every label is powered by **Google Gemini**.

---

## Products

### Delby Novus — Forensic Search
Semantic search over driving video clips using Gemini embeddings. Describe what you're looking for in natural language — "pedestrian crossing near miss", "sudden braking event" — and Novus instantly retrieves matching clips with full forensic analysis including risk levels, situation assessments, and safety recommendations.

**Talk to Video**: Ask any question about a clip. Gemini has access to the perception data, ego reasoning, AND the driver's own voice transcript (transcribed from Hindi/regional languages). It cross-references audio with visual scene data to provide deep, multi-modal answers.

### Delby Perception — Trajectory Prediction & Ego Reasoning
Real-time object detection (YOLO), velocity estimation, and Gemini-guided trajectory prediction. Every second, object velocity history and scene context are sent to Gemini, which predicts behavioral intent and future positions. Ego reasoning explains why the vehicle is driving the way it is.

### Delby Cortex — Intent Classification & Behavioral Prediction
Gemini classifies driver intent, scene complexity, and behavioral patterns. Goes beyond detection to explain not just what happened, but why — and what happens next. Fuses audio transcripts with perception data for enriched behavioral timelines.

### Delby Studio — Data Pipeline Management
End-to-end pipeline for ingesting rosbag data, extracting sensor streams, running YOLO detection, generating Gemini-powered annotations, and producing analysis-ready datasets.

### Delby Ambulance Optimizer — Emergency Route Intelligence
Risk-density mapping using Gemini forensic analysis scores. Identifies high-risk road segments to optimize emergency vehicle routing.

---

## Audio Intelligence

Truck drivers on Indian roads speak broken Hindi mixed with Bengali slang, regional dialects, and road jargon. Audio is recorded in noisy truck cabins with engine rumble and honking. We built a **custom truck denoising model** to clean the audio, then feed it to Gemini. Gemini transcribes, translates, detects emotional state, and extracts driving actions — turning chaotic voice data into structured training signals.

---

## Repository Structure

```
repository_hackathon/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── logo.png                   # Delby logo
├── src/                       # Application source code
│   ├── unified_app.py         # Unified Streamlit dashboard (all products)
│   ├── app.py                 # Novus forensic search standalone app
│   ├── cortex_app.py          # Cortex intent classification standalone app
│   ├── perception_app.py      # Perception viewer standalone app
│   ├── studio_app.py          # Studio pipeline management app
│   ├── ambulance_dashboard.py # Ambulance route optimizer app
│   ├── vector_store.py        # ChromaDB vector store with Gemini embeddings
│   ├── forensic_indexer.py    # Gemini-powered clip analysis and indexing
│   ├── gemini_reasoning.py    # Gemini reasoning engine for Cortex
│   ├── audio_processor.py     # Audio transcription and action label generation
│   ├── perception_processor.py# YOLO + Gemini trajectory prediction pipeline
│   ├── ambulance_optimizer.py # Risk-density computation for routing
│   ├── pipeline.py            # Data pipeline orchestration
│   ├── rosbag_extractor.py    # ROS2 bag file extraction
│   ├── sensor_extractor.py    # Sensor stream extraction utilities
│   ├── studio_extractor.py    # Studio data extraction
│   ├── preprocess_video.py    # Video preprocessing for Gemini analysis
│   └── advanced_preprocess.py # Advanced preprocessing with rich labels
├── docs/                      # Documentation (PDF)
│   ├── technical_report.pdf   # In-depth technical architecture report
│   ├── user_manual.pdf        # Feature guide and usage instructions
│   ├── codebase_guide.pdf     # File-by-file codebase navigation guide
│   └── gemini_integration.pdf # Detailed Gemini integration documentation
├── demos/                     # Demo videos
│   ├── hackathon_demo.mp4     # Gemini hackathon demo (Novus + Cortex)
│   └── final_integrated_demo.mp4 # Full platform demo (all products)
└── scripts/                   # Demo scripts
    ├── hackathon_script.txt   # Hackathon demo voiceover script
    └── script_integrated.txt  # Integrated demo voiceover script
```

---

## Documentation

| Document | Description |
|----------|-------------|
| **Technical Report** (`docs/technical_report.pdf`) | In-depth architecture overview covering the data pipeline, perception algorithms, Gemini integration patterns, vector store design, and system topology. |
| **User Manual** (`docs/user_manual.pdf`) | Feature-by-feature guide to using each product — Novus search, Talk to Video, Cortex analysis, Perception viewer, Studio pipeline, and Ambulance optimizer. |
| **Codebase Guide** (`docs/codebase_guide.pdf`) | File-by-file walkthrough of the repository. Explains what each module does, its dependencies, and how to navigate the codebase. |
| **Gemini Integration** (`docs/gemini_integration.pdf`) | Detailed documentation of every Gemini touchpoint: audio transcription, embeddings, forensic analysis, trajectory prediction, ego reasoning, Talk-to-Video, intent classification, and more. |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your Gemini API key
export GOOGLE_API_KEY="your-api-key-here"

# Launch the unified dashboard
streamlit run src/unified_app.py --server.port 8506 --server.address 0.0.0.0

# Or launch individual products
streamlit run src/app.py --server.port 8501          # Novus
streamlit run src/cortex_app.py --server.port 8505    # Cortex
streamlit run src/perception_app.py --server.port 8503 # Perception
streamlit run src/studio_app.py --server.port 8504     # Studio
```

---

## Technology Stack

- **AI**: Google Gemini (gemini-2.0-flash) — transcription, embeddings, reasoning, analysis
- **Frontend**: Streamlit with custom CSS
- **Object Detection**: YOLOv8 (ultralytics)
- **Vector Store**: ChromaDB with Gemini text-embedding-004
- **Data Format**: ROS2 bag files → extracted frames, point clouds, GPS, audio
- **Audio**: Custom truck denoising model + Gemini multilingual transcription

---

*Built for the Google Gemini Hackathon by the Delby team.*
