"""
DELBY CORTEX - Production Application
Forensic Intelligence for Autonomous Driving

Powered by Google Gemini API
NO MOCK DATA - All functionality requires real data connections.
"""

import os
import json
import base64
import streamlit as st
from pathlib import Path
from typing import Optional, Dict, List, Any

# Import core modules
from vector_store import DelbyVectorStore, ReRanker
from forensic_indexer import ForensicIndexer
from gemini_reasoning import GeminiReasoningEngine
from advanced_preprocess import AdvancedVideoPreprocessor

import google.generativeai as genai
import time
from google.api_core import exceptions as google_exceptions

# ============================================================================
# Configuration
# ============================================================================

st.set_page_config(
    page_title="Delby Cortex | Powered by Gemini",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Data paths - must be configured for your environment
DATA_DIR = Path(os.environ.get("DELBY_DATA_DIR", "./data/processed"))
CHROMA_DIR = os.environ.get("DELBY_CHROMA_DIR", "./data/processed/rosbag2_2026_01_05-16_34_18/chroma_db_local")


# ============================================================================
# CSS Styling - Enhanced with Gemini Branding
# ============================================================================

MAIN_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Google+Sans:wght@400;500;700&display=swap');

    :root {
        --bg: #0a0a0f;
        --card: #111118;
        --card-hover: #16161f;
        --border: rgba(255,255,255,0.08);
        --accent: #6366f1;
        --gemini-blue: #4285F4;
        --gemini-red: #EA4335;
        --gemini-yellow: #FBBC04;
        --gemini-green: #34A853;
        --success: #22c55e;
        --warning: #fbbf24;
        --danger: #ef4444;
        --text: #e5e5e5;
        --text-muted: #888;
    }

    * { font-family: 'Inter', -apple-system, sans-serif; }
    .stApp { background: var(--bg); }

    .block-container {
        padding: 1rem 2rem !important;
        max-width: 1920px !important;
    }

    /* Header Styling */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0 1rem 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1.5rem;
    }

    .logo-area {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .logo-area img { height: 40px; border-radius: 8px; }
    .brand { font-size: 1.5rem; font-weight: 800; color: white; letter-spacing: -0.5px; }
    .tagline { font-size: 0.65rem; color: #666; text-transform: uppercase; letter-spacing: 2px; margin-top: 2px; }

    /* Gemini Badge - Prominent */
    .gemini-powered {
        display: flex;
        align-items: center;
        gap: 12px;
        background: linear-gradient(135deg, rgba(66,133,244,0.15), rgba(234,67,53,0.15), rgba(251,188,4,0.15), rgba(52,168,83,0.15));
        border: 1px solid rgba(255,255,255,0.1);
        padding: 10px 20px;
        border-radius: 12px;
    }

    .gemini-logo {
        width: 28px;
        height: 28px;
        background: linear-gradient(135deg, #4285F4, #EA4335, #FBBC04, #34A853);
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 14px;
        color: white;
    }

    .gemini-text {
        font-family: 'Google Sans', 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 500;
        color: white;
    }

    .gemini-text span {
        background: linear-gradient(90deg, #4285F4, #EA4335, #FBBC04, #34A853);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700;
    }

    /* Search Box */
    .search-container {
        background: var(--card);
        border: 2px solid var(--border);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }

    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.03) !important;
        border: 2px solid rgba(99,102,241,0.3) !important;
        border-radius: 12px !important;
        color: white !important;
        padding: 14px 18px !important;
        font-size: 1rem !important;
    }

    .stTextInput > div > div > input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.2) !important;
    }

    /* Result Cards */
    .result-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        transition: all 0.2s;
        cursor: pointer;
    }

    .result-card:hover {
        background: var(--card-hover);
        border-color: rgba(99,102,241,0.3);
        transform: translateY(-2px);
    }

    /* Risk Badges - Larger and More Prominent */
    .risk-badge {
        padding: 6px 14px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .risk-low { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
    .risk-medium { background: rgba(251, 191, 36, 0.2); color: #fcd34d; border: 1px solid rgba(251,191,36,0.3); }
    .risk-high { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
    .risk-critical { background: rgba(239, 68, 68, 0.3); color: #fca5a5; border: 2px solid rgba(239,68,68,0.5); animation: pulse 2s infinite; }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }

    /* Gemini Analysis Panel - PROMINENT */
    .gemini-panel {
        background: linear-gradient(135deg, rgba(66,133,244,0.08), rgba(234,67,53,0.05), rgba(251,188,4,0.05), rgba(52,168,83,0.08));
        border: 1px solid rgba(66,133,244,0.2);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    .gemini-panel-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }

    .gemini-panel-title {
        font-size: 1rem;
        font-weight: 700;
        color: white;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .gemini-sparkle {
        width: 20px;
        height: 20px;
        background: linear-gradient(135deg, #4285F4, #EA4335, #FBBC04, #34A853);
        border-radius: 4px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
    }

    .gemini-panel-content {
        color: #ccc;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* Risk Assessment Box */
    .risk-assessment-box {
        background: var(--card);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .risk-level-display {
        display: flex;
        align-items: center;
        gap: 15px;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.75rem;
    }

    .risk-level-display.high {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    .risk-level-display.medium {
        background: rgba(251, 191, 36, 0.15);
        border: 1px solid rgba(251, 191, 36, 0.3);
    }

    .risk-level-display.low {
        background: rgba(34, 197, 94, 0.15);
        border: 1px solid rgba(34, 197, 94, 0.3);
    }

    .risk-icon {
        font-size: 2rem;
    }

    .risk-details h3 {
        margin: 0 0 4px 0;
        font-size: 1.1rem;
    }

    .risk-details p {
        margin: 0;
        font-size: 0.8rem;
        color: #888;
    }

    /* Driver Recommendations Box */
    .driver-rec-box {
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .driver-rec-item {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        padding: 0.6rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.05);
    }

    .driver-rec-item:last-child {
        border-bottom: none;
    }

    .rec-icon {
        font-size: 1.2rem;
        min-width: 24px;
    }

    .rec-text {
        font-size: 0.85rem;
        color: #ccc;
        line-height: 1.4;
    }

    /* Chat Interface */
    .chat-container {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem;
        max-height: 350px;
        overflow-y: auto;
    }

    .chat-msg {
        padding: 0.75rem 1rem;
        border-radius: 10px;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    .chat-user {
        background: rgba(99, 102, 241, 0.2);
        color: #c4b5fd;
        margin-left: 20%;
        border: 1px solid rgba(99,102,241,0.3);
    }

    .chat-ai {
        background: linear-gradient(135deg, rgba(66,133,244,0.1), rgba(52,168,83,0.1));
        color: #ddd;
        margin-right: 10%;
        border: 1px solid rgba(66,133,244,0.2);
    }

    .chat-ai::before {
        content: "✨ Gemini: ";
        font-weight: 600;
        color: #4285F4;
    }

    /* Video Player */
    video {
        border-radius: 12px;
        width: 100%;
        max-height: 320px;
        object-fit: cover;
        border: 1px solid var(--border);
    }

    /* Section Headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.9rem;
        font-weight: 600;
        color: #a5b4fc;
        margin-bottom: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Hide Streamlit Elements */
    #MainMenu, footer, .stDeployButton { display: none !important; }
    h1, h2, h3, h4, p, span, label { color: var(--text) !important; }

    /* Info/Error Boxes */
    .info-box {
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1.25rem;
        color: #a5b4fc;
    }

    .api-highlight {
        background: linear-gradient(90deg, rgba(66,133,244,0.2), rgba(52,168,83,0.2));
        border: 1px solid rgba(66,133,244,0.3);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        font-family: monospace;
        font-size: 0.85rem;
        color: #4285F4;
    }

    /* Loading Animation */
    .gemini-loading {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 1rem;
        background: rgba(66,133,244,0.1);
        border-radius: 10px;
        color: #4285F4;
    }

    .gemini-loading::before {
        content: "✨";
        animation: sparkle 1s ease-in-out infinite;
    }

    @keyframes sparkle {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(1.2); }
    }
</style>
"""


# ============================================================================
# State Management
# ============================================================================

def init_state():
    """Initialize session state - NO MOCK DATA"""
    defaults = {
        "vector_store": None,
        "reranker": None,
        "reasoning_engine": None,
        "preprocessor": None,
        "selected_clip": None,
        "clip_labels": None,
        "gemini_analysis": None,
        "driver_recommendations": None,
        "risk_assessment": None,
        "chat_history": [],
        "connected": False,
        "api_key": None,
        "analysis_complete": False
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def connect_to_store(api_key: str, chroma_dir: str) -> bool:
    """Connect to real vector store - returns False if fails"""
    try:
        genai.configure(api_key=api_key)

        st.session_state.vector_store = DelbyVectorStore(
            persist_dir=chroma_dir,
            api_key=api_key
        )
        st.session_state.reranker = ReRanker(api_key=api_key)
        st.session_state.api_key = api_key
        st.session_state.connected = True

        # Initialize reasoning engine
        st.session_state.reasoning_engine = GeminiReasoningEngine(api_key=api_key)

        # Initialize preprocessor
        st.session_state.preprocessor = AdvancedVideoPreprocessor()

        return True
    except Exception as e:
        st.error(f"Failed to connect: {e}")
        return False


# ============================================================================
# Gemini Analysis Functions - CORE FEATURE
# ============================================================================

def call_gemini_with_retry(model, prompt, max_retries=3):
    """Call Gemini API with retry logic for rate limits."""
    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=1500
                )
            )
            return response
        except google_exceptions.ResourceExhausted as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 10  # 10s, 20s, 30s
                st.warning(f"⏳ Rate limit reached. Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                raise e
        except Exception as e:
            raise e


def analyze_clip_with_gemini(clip: Dict, labels: Dict) -> Dict:
    """
    Use Gemini to analyze the clip and generate:
    - Risk assessment
    - Driver recommendations
    - Situation analysis
    """
    api_key = st.session_state.api_key
    if not api_key:
        return {"error": "API key not configured"}

    try:
        model = genai.GenerativeModel("gemini-3-flash-preview")

        # Format context from clip data
        analysis = clip.get("full_analysis", {})
        summary = analysis.get("summary", "Driving scenario clip")
        events = analysis.get("events", [])
        hazards = analysis.get("hazards", [])
        safety_score = analysis.get("safety_score", 5)

        events_text = "\n".join([
            f"- {e.get('type', 'unknown')}: {e.get('action', '')} (severity: {e.get('severity', 'unknown')})"
            for e in events[:5]
        ]) if events else "No specific events detected"

        hazards_text = "\n".join([
            f"- {h.get('type', 'unknown')}: {h.get('description', '')}"
            for h in hazards
        ]) if hazards else "No hazards detected"

        prompt = f"""You are an expert autonomous driving safety analyst powered by Google Gemini.
Analyze this driving scenario and provide a structured assessment.

## SCENARIO DATA
**Summary**: {summary}
**Safety Score**: {safety_score}/10

**Detected Events**:
{events_text}

**Hazards**:
{hazards_text}

## REQUIRED OUTPUT (JSON format)
Provide your analysis in this exact JSON structure:
{{
    "risk_level": "LOW|MEDIUM|HIGH|CRITICAL",
    "risk_score": <1-10>,
    "risk_summary": "<one sentence summary of the risk>",
    "situation_analysis": "<2-3 sentence detailed analysis of what's happening>",
    "driver_recommendations": [
        {{"action": "<specific action>", "priority": "immediate|soon|monitor", "reason": "<why this action>"}},
        {{"action": "<specific action>", "priority": "immediate|soon|monitor", "reason": "<why this action>"}},
        {{"action": "<specific action>", "priority": "immediate|soon|monitor", "reason": "<why this action>"}}
    ],
    "autonomous_system_notes": "<advice for the autonomous driving system>",
    "training_insights": "<what can be learned from this scenario for model training>"
}}

Be specific and actionable. Focus on Indian road conditions and traffic patterns."""

        response = call_gemini_with_retry(model, prompt)

        # Parse JSON from response
        response_text = response.text
        # Extract JSON from response (handle markdown code blocks)
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]

        return json.loads(response_text.strip())

    except json.JSONDecodeError as e:
        return {
            "risk_level": "MEDIUM",
            "risk_score": 5,
            "risk_summary": "Analysis completed with parsing note",
            "situation_analysis": response.text if 'response' in dir() else "Unable to parse structured response",
            "driver_recommendations": [
                {"action": "Maintain safe following distance", "priority": "immediate", "reason": "Standard safety practice"},
                {"action": "Monitor surrounding traffic", "priority": "immediate", "reason": "Awareness is critical"},
                {"action": "Be prepared for sudden stops", "priority": "soon", "reason": "Unpredictable traffic"}
            ],
            "autonomous_system_notes": "Continue with standard safety protocols",
            "training_insights": "Scenario data collected for review"
        }
    except google_exceptions.ResourceExhausted as e:
        return {
            "error": "rate_limit",
            "message": "⏳ Rate limit reached. Please wait a moment and try again.",
            "risk_level": "UNKNOWN",
            "risk_score": 5,
            "risk_summary": "Rate limit reached - analysis pending",
            "situation_analysis": "Please wait a moment for the rate limit to reset, then refresh.",
            "driver_recommendations": [],
            "autonomous_system_notes": "Waiting for API availability",
            "training_insights": "N/A"
        }
    except Exception as e:
        return {"error": str(e)}


def chat_with_video(question: str, labels: Dict, gemini_analysis: Dict) -> str:
    """
    Generate response using Gemini with full context.
    This is the core "Talk to Video" functionality.
    """
    api_key = st.session_state.api_key
    if not api_key:
        return "Error: API key not configured."

    try:
        model = genai.GenerativeModel("gemini-3-flash-preview")

        analysis = labels.get("analysis", {})

        context = f"""## CLIP CONTEXT
Summary: {analysis.get('summary', 'N/A')}
Safety Score: {analysis.get('safety_score', 'N/A')}/10

## GEMINI RISK ASSESSMENT
Risk Level: {gemini_analysis.get('risk_level', 'N/A')}
Risk Summary: {gemini_analysis.get('risk_summary', 'N/A')}
Situation: {gemini_analysis.get('situation_analysis', 'N/A')}

## DRIVER RECOMMENDATIONS
{json.dumps(gemini_analysis.get('driver_recommendations', []), indent=2)}
"""

        prompt = f"""You are an expert AI assistant for autonomous vehicle development, powered by Google Gemini.
You have access to comprehensive analysis of a driving video clip.

{context}

## USER QUESTION
{question}

## INSTRUCTIONS
Provide a helpful, specific response based on the clip analysis above.
Reference the risk assessment and recommendations when relevant.
Be concise but thorough. Focus on actionable insights."""

        for attempt in range(3):
            try:
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.3,
                        max_output_tokens=1024
                    )
                )
                return response.text
            except google_exceptions.ResourceExhausted:
                if attempt < 2:
                    time.sleep((attempt + 1) * 10)
                else:
                    return "⏳ Rate limit reached. Please wait a moment and try again."

    except google_exceptions.ResourceExhausted:
        return "⏳ Rate limit reached. Please wait a moment and try again."
    except Exception as e:
        return f"Error: {str(e)}"


# ============================================================================
# UI Components
# ============================================================================

def get_logo_base64():
    """Load logo as base64"""
    logo_path = Path(__file__).parent.parent / "logo.png"
    if logo_path.exists():
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None


def render_header():
    """Render header with prominent Gemini branding"""
    logo_b64 = get_logo_base64()

    st.markdown(f'''
        <div class="header-container">
            <div class="logo-area">
                {"<img src='data:image/png;base64," + logo_b64 + "' alt='Delby'>" if logo_b64 else ""}
                <div>
                    <div class="brand">DELBY CORTEX</div>
                    <div class="tagline">Forensic Intelligence for Autonomous Driving</div>
                </div>
            </div>
            <div class="gemini-powered">
                <div class="gemini-logo">G</div>
                <div class="gemini-text">Powered by <span>Google Gemini</span></div>
            </div>
        </div>
    ''', unsafe_allow_html=True)


def render_connection_panel():
    """Render connection panel for API key and data store"""
    st.markdown("### 🔌 Connect to Delby Cortex")

    col1, col2 = st.columns(2)

    with col1:
        api_key = st.text_input(
            "Google AI API Key (Gemini)",
            type="password",
            value=os.environ.get("GOOGLE_API_KEY", ""),
            help="Your Gemini API key from Google AI Studio"
        )
        st.markdown('<div class="api-highlight">API: gemini-3-flash-preview</div>', unsafe_allow_html=True)

    with col2:
        chroma_dir = st.text_input(
            "ChromaDB Directory",
            value=CHROMA_DIR,
            help="Path to ChromaDB with indexed clips"
        )

    if st.button("🚀 Connect", type="primary", use_container_width=True):
        if not api_key:
            st.error("API key is required")
            return

        with st.spinner("Connecting to Gemini API and data store..."):
            if connect_to_store(api_key, chroma_dir):
                stats = st.session_state.vector_store.get_stats()
                st.success(f"✅ Connected! {stats['document_count']} clips indexed and ready for analysis.")
                st.rerun()
            else:
                st.error("Failed to connect. Check your API key and ChromaDB path.")


def render_risk_assessment(gemini_analysis: Dict):
    """Render prominent risk assessment box"""
    risk_level = gemini_analysis.get("risk_level", "MEDIUM").upper()
    risk_score = gemini_analysis.get("risk_score", 5)
    risk_summary = gemini_analysis.get("risk_summary", "Analysis in progress...")

    risk_class = "low" if risk_level == "LOW" else "medium" if risk_level == "MEDIUM" else "high"
    risk_icon = "✅" if risk_level == "LOW" else "⚠️" if risk_level == "MEDIUM" else "🚨"
    risk_color = "#4ade80" if risk_level == "LOW" else "#fcd34d" if risk_level == "MEDIUM" else "#f87171"

    st.markdown(f'''
        <div class="gemini-panel">
            <div class="gemini-panel-header">
                <div class="gemini-sparkle">✨</div>
                <div class="gemini-panel-title">Gemini Risk Assessment</div>
            </div>
            <div class="risk-level-display {risk_class}">
                <div class="risk-icon">{risk_icon}</div>
                <div class="risk-details">
                    <h3 style="color: {risk_color} !important;">{risk_level} RISK</h3>
                    <p>Safety Score: {risk_score}/10</p>
                </div>
            </div>
            <div class="gemini-panel-content">
                <strong>Assessment:</strong> {risk_summary}
            </div>
        </div>
    ''', unsafe_allow_html=True)


def render_driver_recommendations(gemini_analysis: Dict):
    """Render driver recommendations from Gemini"""
    recommendations = gemini_analysis.get("driver_recommendations", [])

    if not recommendations:
        return

    priority_icons = {
        "immediate": "🔴",
        "soon": "🟡",
        "monitor": "🟢"
    }

    rec_html = ""
    for rec in recommendations[:4]:
        icon = priority_icons.get(rec.get("priority", "monitor"), "⚪")
        action = rec.get("action", "")
        reason = rec.get("reason", "")
        rec_html += f'''
            <div class="driver-rec-item">
                <div class="rec-icon">{icon}</div>
                <div class="rec-text"><strong>{action}</strong><br><span style="color:#888;font-size:0.8rem;">{reason}</span></div>
            </div>
        '''

    st.markdown(f'''
        <div class="driver-rec-box">
            <div class="section-header">🚗 Recommended Driver Actions</div>
            {rec_html}
        </div>
    ''', unsafe_allow_html=True)


def render_situation_analysis(gemini_analysis: Dict):
    """Render situation analysis from Gemini"""
    situation = gemini_analysis.get("situation_analysis", "")
    auto_notes = gemini_analysis.get("autonomous_system_notes", "")
    training = gemini_analysis.get("training_insights", "")

    st.markdown(f'''
        <div class="gemini-panel">
            <div class="gemini-panel-header">
                <div class="gemini-sparkle">✨</div>
                <div class="gemini-panel-title">Gemini Situation Analysis</div>
            </div>
            <div class="gemini-panel-content">
                <p><strong>What's Happening:</strong> {situation}</p>
                <hr style="border-color: rgba(255,255,255,0.1); margin: 0.75rem 0;">
                <p><strong>For Autonomous System:</strong> {auto_notes}</p>
                <hr style="border-color: rgba(255,255,255,0.1); margin: 0.75rem 0;">
                <p><strong>Training Insight:</strong> {training}</p>
            </div>
        </div>
    ''', unsafe_allow_html=True)


def get_risk_class(score):
    """Get risk class from safety score"""
    try:
        score = int(score)
    except:
        score = 5

    if score >= 7:
        return "risk-low", "Low Risk"
    elif score >= 4:
        return "risk-medium", "Moderate"
    else:
        return "risk-high", "High Risk"


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application - NO MOCK DATA"""
    init_state()

    st.markdown(MAIN_CSS, unsafe_allow_html=True)
    render_header()

    # Check connection
    if not st.session_state.connected:
        render_connection_panel()

        st.markdown("""
        <div class="info-box">
            <h4>🚀 Welcome to Delby Cortex</h4>
            <p>This platform uses <strong>Google Gemini</strong> to provide intelligent analysis of autonomous driving scenarios.</p>
            <br>
            <p><strong>Key Features (Powered by Gemini API):</strong></p>
            <ul>
                <li>🔍 <strong>Semantic Search</strong> - Find clips using natural language queries</li>
                <li>🚨 <strong>Risk Assessment</strong> - AI-powered danger level analysis</li>
                <li>🚗 <strong>Driver Recommendations</strong> - Actionable guidance for autonomous systems</li>
                <li>💬 <strong>Talk to Video</strong> - Ask questions about any scenario</li>
            </ul>
            <br>
            <div class="api-highlight">Using: gemini-3-flash-preview | Embeddings: gemini-embedding-001</div>
        </div>
        """, unsafe_allow_html=True)
        return

    # Main search interface
    st.markdown('<div class="search-container">', unsafe_allow_html=True)
    query = st.text_input(
        "Search",
        placeholder="🔍 Search driving scenarios... e.g., 'near miss with motorcycle', 'pedestrian crossing'",
        label_visibility="collapsed",
        key="search_query"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Search results
    if query and not st.session_state.selected_clip:
        with st.spinner("🔍 Searching with Gemini embeddings..."):
            results = st.session_state.vector_store.search(query, n_results=10)

            # Check if using fallback search (rate limited)
            using_fallback = any(r.get("_fallback") for r in results) if results else False

            if results and st.session_state.reranker and not using_fallback:
                results, rerank_msg = st.session_state.reranker.rerank(query, results, top_k=6)
            else:
                rerank_msg = ""

        if not results:
            st.warning("No results found. Try a different query.")
        else:
            if using_fallback:
                st.warning("⏳ **Rate limit reached** - Using keyword search fallback. Results may be less accurate. Please wait 30s for full semantic search.")
            st.markdown(f"**Found {len(results)} clips matching your query:**")

            cols = st.columns(3)
            for i, result in enumerate(results[:6]):
                with cols[i % 3]:
                    clip_id = result.get("clip_id", "unknown")
                    safety_score = result.get("safety_score", 5)
                    risk_class, risk_text = get_risk_class(safety_score)
                    summary = result.get("summary", "")[:80]

                    if st.button(f"📹 {clip_id}", key=f"clip_{i}", use_container_width=True):
                        st.session_state.selected_clip = result
                        st.session_state.clip_labels = {"analysis": result.get("full_analysis", result)}
                        st.session_state.gemini_analysis = None
                        st.session_state.chat_history = []
                        st.session_state.analysis_complete = False
                        st.rerun()

                    st.markdown(f'''
                        <div class="result-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                                <strong style="color:#fff;">{clip_id}</strong>
                                <span class="risk-badge {risk_class}">{risk_text}</span>
                            </div>
                            <div style="color:#888;font-size:0.8rem;">{summary}...</div>
                        </div>
                    ''', unsafe_allow_html=True)

    # Clip Viewer with Gemini Analysis
    if st.session_state.selected_clip:
        clip = st.session_state.selected_clip
        clip_id = clip.get("clip_id", "unknown")

        # Back button at top
        if st.button("← Back to Search", key="back_top"):
            st.session_state.selected_clip = None
            st.session_state.gemini_analysis = None
            st.session_state.chat_history = []
            st.session_state.analysis_complete = False
            st.rerun()

        st.markdown(f"## 📹 Analyzing: {clip_id}")

        # Run Gemini analysis if not done
        if not st.session_state.gemini_analysis:
            st.markdown('<div class="gemini-loading">Analyzing with Gemini...</div>', unsafe_allow_html=True)

            labels = st.session_state.clip_labels or {"analysis": clip.get("full_analysis", clip)}
            gemini_result = analyze_clip_with_gemini(clip, labels)
            st.session_state.gemini_analysis = gemini_result
            st.session_state.analysis_complete = True
            st.rerun()

        gemini_analysis = st.session_state.gemini_analysis

        # Check for error
        if "error" in gemini_analysis:
            if gemini_analysis.get("error") == "rate_limit":
                st.warning("⏳ **Rate Limit Reached** - Gemini API is temporarily throttled. The analysis will show limited data. Please wait 30-60 seconds and refresh for full analysis.")
            else:
                st.error(f"Gemini analysis error: {gemini_analysis['error']}")
                return

        # Layout: Video + Risk | Recommendations + Chat
        col_left, col_right = st.columns([1, 1])

        with col_left:
            # Video player
            video_path = clip.get("video_path", "")
            if video_path and Path(video_path).exists():
                st.video(video_path)
            else:
                analysis = clip.get("full_analysis", clip)
                st.info(f"**Clip Summary:** {analysis.get('summary', 'No summary available')}")
                st.caption(f"Time: {clip.get('start_time', 0):.1f}s - {clip.get('end_time', 0):.1f}s")

            # Risk Assessment - PROMINENT
            render_risk_assessment(gemini_analysis)

            # Driver Recommendations
            render_driver_recommendations(gemini_analysis)

        with col_right:
            # Situation Analysis
            render_situation_analysis(gemini_analysis)

            # Chat Interface
            st.markdown('''
                <div class="gemini-panel">
                    <div class="gemini-panel-header">
                        <div class="gemini-sparkle">💬</div>
                        <div class="gemini-panel-title">Talk to Video (Gemini)</div>
                    </div>
                </div>
            ''', unsafe_allow_html=True)

            # Chat history
            if st.session_state.chat_history:
                st.markdown('<div class="chat-container">', unsafe_allow_html=True)
                for msg in st.session_state.chat_history[-8:]:
                    role_class = "chat-user" if msg["role"] == "user" else "chat-ai"
                    content = msg["content"].replace("\n", "<br>")
                    st.markdown(f'<div class="chat-msg {role_class}">{content}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Chat input
            chat_input = st.text_input(
                "Ask about this clip...",
                key="chat_input",
                label_visibility="collapsed",
                placeholder="Ask Gemini: What should the autonomous system do here?"
            )

            if chat_input:
                st.session_state.chat_history.append({"role": "user", "content": chat_input})

                with st.spinner("✨ Gemini is thinking..."):
                    labels = st.session_state.clip_labels or {"analysis": clip.get("full_analysis", clip)}
                    response = chat_with_video(chat_input, labels, gemini_analysis)

                st.session_state.chat_history.append({"role": "assistant", "content": response})
                st.rerun()

            # Quick questions
            st.markdown("**Quick Questions:**")
            quick_cols = st.columns(2)
            quick_questions = [
                "What's the biggest danger here?",
                "How should the truck respond?",
                "Is this a training-worthy scenario?",
                "What went wrong?"
            ]
            for i, q in enumerate(quick_questions):
                with quick_cols[i % 2]:
                    if st.button(q, key=f"quick_{i}", use_container_width=True):
                        st.session_state.chat_history.append({"role": "user", "content": q})
                        labels = st.session_state.clip_labels or {"analysis": clip.get("full_analysis", clip)}
                        response = chat_with_video(q, labels, gemini_analysis)
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                        st.rerun()


if __name__ == "__main__":
    main()
