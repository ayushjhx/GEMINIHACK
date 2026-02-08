"""
Gemini Reasoning Features for Delby Cortex
Continuous AI-powered reasoning and analysis for autonomous driving

Features implemented:
1. Real-time Co-Pilot Commentary
2. Predictive Trajectory Analysis
3. Decision Explanation Engine
4. Fleet-Wide Pattern Mining
5. Incident Root Cause Analysis
6. Regulatory Compliance Auditor
7. Training Data Quality Scorer
8. Counterfactual Analysis
9. Natural Language to Scenario Query
10. Continuous Safety Monitor
"""

import json
import os
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import time

# Try importing Gemini
GEMINI_AVAILABLE = False
try:
    import google.generativeai as genai
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    GEMINI_AVAILABLE = True
except ImportError:
    print("Warning: google-generativeai not available")


# ============================================================================
# Data Classes for Reasoning Outputs
# ============================================================================

@dataclass
class CopilotCommentary:
    """Real-time commentary output"""
    timestamp: float
    narration: str
    current_situation: str
    hazards: List[str]
    recommendations: List[str]
    confidence: float


@dataclass
class TrajectoryPrediction:
    """Trajectory prediction for an object"""
    object_id: str
    object_type: str
    current_position: Tuple[float, float]
    current_velocity: float
    predictions: List[Dict]  # [{time: 1.0, position: (x, y), confidence: 0.9}, ...]
    interaction_risks: List[str]
    reasoning: str


@dataclass
class DecisionExplanation:
    """Explanation for an autonomous driving decision"""
    action_taken: str
    trigger_factors: List[str]
    alternatives_considered: List[Dict]
    selected_reason: str
    optimality_assessment: str
    improvement_suggestions: List[str]


@dataclass
class IncidentAnalysis:
    """Root cause analysis of an incident"""
    incident_type: str
    primary_cause: str
    contributing_factors: List[str]
    chain_of_events: List[Dict]
    first_intervention_point: str
    prevention_recommendations: List[str]
    perception_gaps: List[str]
    sensor_limitations: List[str]


@dataclass
class ComplianceReport:
    """Regulatory compliance assessment"""
    timestamp: float
    compliant: bool
    violations: List[Dict]
    warnings: List[Dict]
    speed_compliance: bool
    signal_compliance: bool
    lane_discipline: bool
    following_distance_safe: bool


@dataclass
class TrainingDataScore:
    """Quality score for training data"""
    clip_id: str
    overall_score: float
    scenario_rarity: float
    perception_challenge: float
    decision_complexity: float
    label_quality: float
    sensor_coverage: float
    recommended_models: List[str]
    labeling_priority: str
    similar_scenarios_needed: List[str]


@dataclass
class CounterfactualResult:
    """Result of counterfactual analysis"""
    original_scenario: str
    counterfactual_condition: str
    predicted_outcome: str
    risk_change: str
    safety_margin_impact: str
    recommended_response: str


@dataclass
class SafetyAlert:
    """Safety monitoring alert"""
    timestamp: float
    alert_type: str
    severity: str  # "info", "warning", "critical"
    description: str
    recommended_action: str
    auto_response: Optional[str]


# ============================================================================
# Main Gemini Reasoning Engine
# ============================================================================

class GeminiReasoningEngine:
    """
    Gemini-powered reasoning engine for autonomous driving analysis.
    Provides continuous intelligent analysis of driving scenarios.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3-flash-preview"
    ):
        """
        Initialize the reasoning engine.

        Args:
            api_key: Google AI API key
            model_name: Gemini model to use
        """
        if not GEMINI_AVAILABLE:
            raise ImportError("google-generativeai package required")

        genai.configure(api_key=api_key)

        # Configure safety settings for driving analysis
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

        self.model = genai.GenerativeModel(
            model_name=model_name,
            safety_settings=safety_settings
        )

        # For structured output
        self.json_config = genai.types.GenerationConfig(
            temperature=0.2,
            response_mime_type="application/json"
        )

        self.narrative_config = genai.types.GenerationConfig(
            temperature=0.7,
            max_output_tokens=1024
        )

        # Context window for continuous analysis
        self.context_window: List[Dict] = []
        self.max_context_frames = 30  # ~5 seconds at 6fps

    def _add_to_context(self, frame_data: Dict):
        """Add frame to rolling context window"""
        self.context_window.append(frame_data)
        if len(self.context_window) > self.max_context_frames:
            self.context_window.pop(0)

    def _get_context_summary(self) -> str:
        """Get summary of recent context"""
        if not self.context_window:
            return "No recent context available."

        recent = self.context_window[-10:]  # Last 10 frames
        summary_parts = []

        for frame in recent:
            ts = frame.get('timestamp', 0)
            objects = frame.get('objects', [])
            risk = frame.get('scene_risk_level', 'unknown')

            obj_summary = []
            for obj in objects[:5]:  # Top 5 objects
                obj_summary.append(f"{obj.get('category', 'unknown')} at {obj.get('velocity', {}).get('speed_kmph', 0):.0f}km/h")

            summary_parts.append(f"t={ts:.1f}s: {', '.join(obj_summary)} [Risk: {risk}]")

        return "\n".join(summary_parts)

    # ========================================================================
    # Feature 1: Real-Time Co-Pilot Commentary
    # ========================================================================

    def generate_copilot_commentary(
        self,
        frame_data: Dict,
        ego_state: Optional[Dict] = None
    ) -> CopilotCommentary:
        """
        Generate real-time driving commentary like an expert instructor.

        Args:
            frame_data: Current frame labels from preprocessor
            ego_state: Ego vehicle state (speed, steering, etc.)

        Returns:
            CopilotCommentary with narration and recommendations
        """
        self._add_to_context(frame_data)

        prompt = f"""You are an expert driving instructor providing real-time commentary for an autonomous truck.

Current Scene Analysis:
{json.dumps(frame_data, indent=2, default=str)}

Ego Vehicle State:
{json.dumps(ego_state or {}, indent=2)}

Recent Context (last 5 seconds):
{self._get_context_summary()}

Provide real-time commentary as JSON:
{{
    "narration": "Natural spoken narration of what's happening (2-3 sentences)",
    "current_situation": "Brief assessment of the driving situation",
    "hazards": ["List of current hazards to watch"],
    "recommendations": ["Specific driving recommendations"],
    "confidence": 0.0-1.0
}}

Be concise but informative. Focus on actionable insights for safe driving.
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return CopilotCommentary(
                timestamp=frame_data.get('timestamp', 0),
                narration=result.get('narration', ''),
                current_situation=result.get('current_situation', ''),
                hazards=result.get('hazards', []),
                recommendations=result.get('recommendations', []),
                confidence=result.get('confidence', 0.5)
            )
        except Exception as e:
            return CopilotCommentary(
                timestamp=frame_data.get('timestamp', 0),
                narration=f"Analysis error: {str(e)}",
                current_situation="Unable to analyze",
                hazards=[],
                recommendations=[],
                confidence=0.0
            )

    # ========================================================================
    # Feature 2: Predictive Trajectory Analysis
    # ========================================================================

    def predict_trajectories(
        self,
        frame_data: Dict,
        prediction_horizons: List[float] = [1.0, 3.0, 5.0]
    ) -> List[TrajectoryPrediction]:
        """
        Predict future trajectories for all detected objects.

        Args:
            frame_data: Current frame labels
            prediction_horizons: Time horizons in seconds

        Returns:
            List of trajectory predictions for each object
        """
        objects = frame_data.get('objects', [])
        if not objects:
            return []

        prompt = f"""Analyze these detected objects and predict their trajectories:

Objects:
{json.dumps(objects, indent=2, default=str)}

Scene Context:
- Lanes: {json.dumps(frame_data.get('lanes', []), default=str)}
- Traffic lights: {json.dumps(frame_data.get('traffic_lights', []), default=str)}
- Risk level: {frame_data.get('scene_risk_level', 'unknown')}

Recent motion context:
{self._get_context_summary()}

For each object, predict position at t+{prediction_horizons}s.
Consider:
- Current velocity and acceleration
- Road geometry and lanes
- Typical behavior patterns
- Interactions between objects

Output JSON array:
[{{
    "object_id": "id",
    "object_type": "type",
    "current_position": [x, y],
    "current_velocity": kmph,
    "predictions": [
        {{"time": 1.0, "position": [x, y], "confidence": 0.9}},
        {{"time": 3.0, "position": [x, y], "confidence": 0.7}},
        {{"time": 5.0, "position": [x, y], "confidence": 0.5}}
    ],
    "interaction_risks": ["potential risks with other objects"],
    "reasoning": "Why this trajectory is predicted"
}}]
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            results = json.loads(response.text)

            predictions = []
            for r in results:
                predictions.append(TrajectoryPrediction(
                    object_id=r.get('object_id', ''),
                    object_type=r.get('object_type', ''),
                    current_position=tuple(r.get('current_position', [0, 0])),
                    current_velocity=r.get('current_velocity', 0),
                    predictions=r.get('predictions', []),
                    interaction_risks=r.get('interaction_risks', []),
                    reasoning=r.get('reasoning', '')
                ))

            return predictions
        except Exception as e:
            print(f"Trajectory prediction error: {e}")
            return []

    # ========================================================================
    # Feature 3: Decision Explanation Engine
    # ========================================================================

    def explain_decision(
        self,
        action_taken: str,
        frame_data: Dict,
        model_outputs: Optional[Dict] = None
    ) -> DecisionExplanation:
        """
        Explain why the autonomous system took a specific action.

        Args:
            action_taken: The action that was taken (e.g., "emergency_brake", "lane_change_left")
            frame_data: Frame data at decision time
            model_outputs: Optional perception model outputs

        Returns:
            DecisionExplanation with reasoning
        """
        prompt = f"""The autonomous truck just performed: {action_taken}

Sensor data at decision time:
{json.dumps(frame_data, indent=2, default=str)}

Model perception outputs:
{json.dumps(model_outputs or {}, indent=2, default=str)}

Recent context:
{self._get_context_summary()}

Explain this decision as JSON:
{{
    "trigger_factors": ["What triggered this decision"],
    "alternatives_considered": [
        {{"action": "alternative1", "rejected_reason": "why not chosen"}},
        {{"action": "alternative2", "rejected_reason": "why not chosen"}}
    ],
    "selected_reason": "Why this action was chosen",
    "optimality_assessment": "Was this the optimal decision? Analysis.",
    "improvement_suggestions": ["What could have been done differently"]
}}

Be specific about the reasoning chain from perception to action.
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return DecisionExplanation(
                action_taken=action_taken,
                trigger_factors=result.get('trigger_factors', []),
                alternatives_considered=result.get('alternatives_considered', []),
                selected_reason=result.get('selected_reason', ''),
                optimality_assessment=result.get('optimality_assessment', ''),
                improvement_suggestions=result.get('improvement_suggestions', [])
            )
        except Exception as e:
            return DecisionExplanation(
                action_taken=action_taken,
                trigger_factors=[f"Error: {str(e)}"],
                alternatives_considered=[],
                selected_reason="Unable to analyze",
                optimality_assessment="Analysis failed",
                improvement_suggestions=[]
            )

    # ========================================================================
    # Feature 4: Fleet-Wide Pattern Mining
    # ========================================================================

    def mine_patterns(
        self,
        query: str,
        clip_analyses: List[Dict],
        max_results: int = 10
    ) -> Dict:
        """
        Find patterns across fleet driving history.

        Args:
            query: Natural language query (e.g., "emergency brakes near schools")
            clip_analyses: List of analyzed clips from the fleet
            max_results: Maximum results to return

        Returns:
            Pattern mining results with insights
        """
        # Prepare summary of available data
        clips_summary = []
        for clip in clip_analyses[:50]:  # Limit for context
            clips_summary.append({
                "clip_id": clip.get("clip_id"),
                "summary": clip.get("analysis", {}).get("summary", ""),
                "events": [e.get("type") for e in clip.get("analysis", {}).get("events", [])],
                "safety_score": clip.get("analysis", {}).get("safety_score"),
                "location": clip.get("metadata", {}).get("location", "unknown")
            })

        prompt = f"""You are analyzing driving data from an autonomous trucking fleet.

User Query: "{query}"

Available clips summary:
{json.dumps(clips_summary, indent=2)}

Analyze and respond with JSON:
{{
    "matching_clips": ["clip_ids that match the query"],
    "pattern_summary": "Summary of the pattern found",
    "frequency": "How often this occurs",
    "common_factors": ["Common factors in matching scenarios"],
    "risk_assessment": "Overall risk assessment of this pattern",
    "recommendations": ["Recommendations for the fleet"],
    "model_training_value": "Value for model improvement",
    "follow_up_queries": ["Suggested follow-up questions"]
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)
            return result
        except Exception as e:
            return {"error": str(e)}

    # ========================================================================
    # Feature 5: Incident Root Cause Analysis
    # ========================================================================

    def analyze_incident(
        self,
        incident_frame: Dict,
        pre_incident_context: List[Dict],
        incident_type: str = "unknown"
    ) -> IncidentAnalysis:
        """
        Analyze root cause of an incident.

        Args:
            incident_frame: Frame data when incident occurred
            pre_incident_context: Frames leading up to incident (30 seconds)
            incident_type: Type of incident if known

        Returns:
            IncidentAnalysis with root cause and recommendations
        """
        prompt = f"""An incident occurred. Analyze the root cause.

Incident type: {incident_type}

Incident frame data:
{json.dumps(incident_frame, indent=2, default=str)}

Pre-incident context (30 seconds before):
{json.dumps(pre_incident_context[-30:], indent=2, default=str)}

Determine:
1. Primary cause of incident
2. Contributing factors (environmental, behavioral, technical)
3. Chain of events leading to incident (timeline)
4. First point where intervention could have prevented it
5. Specific recommendations to prevent similar incidents
6. Any perception model gaps
7. Any sensor limitations

Output JSON:
{{
    "incident_type": "classified incident type",
    "primary_cause": "Main cause",
    "contributing_factors": ["factor1", "factor2"],
    "chain_of_events": [
        {{"time": -10.0, "event": "what happened"}},
        {{"time": -5.0, "event": "what happened"}},
        {{"time": 0.0, "event": "incident"}}
    ],
    "first_intervention_point": "When/how could this be prevented",
    "prevention_recommendations": ["specific recommendations"],
    "perception_gaps": ["any detection failures"],
    "sensor_limitations": ["any sensor issues"]
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return IncidentAnalysis(
                incident_type=result.get('incident_type', incident_type),
                primary_cause=result.get('primary_cause', 'Unknown'),
                contributing_factors=result.get('contributing_factors', []),
                chain_of_events=result.get('chain_of_events', []),
                first_intervention_point=result.get('first_intervention_point', ''),
                prevention_recommendations=result.get('prevention_recommendations', []),
                perception_gaps=result.get('perception_gaps', []),
                sensor_limitations=result.get('sensor_limitations', [])
            )
        except Exception as e:
            return IncidentAnalysis(
                incident_type=incident_type,
                primary_cause=f"Analysis error: {str(e)}",
                contributing_factors=[],
                chain_of_events=[],
                first_intervention_point="",
                prevention_recommendations=[],
                perception_gaps=[],
                sensor_limitations=[]
            )

    # ========================================================================
    # Feature 6: Regulatory Compliance Auditor
    # ========================================================================

    def audit_compliance(
        self,
        frame_data: Dict,
        ego_state: Dict,
        regulations: Optional[Dict] = None
    ) -> ComplianceReport:
        """
        Check regulatory compliance for the current driving state.

        Args:
            frame_data: Current frame labels
            ego_state: Ego vehicle state
            regulations: Applicable regulations (speed limits, etc.)

        Returns:
            ComplianceReport with violations and warnings
        """
        default_regulations = {
            "speed_limit_kmph": 80,
            "min_following_distance_seconds": 3.0,
            "lane_discipline_required": True,
            "signal_obedience_required": True
        }
        regs = regulations or default_regulations

        prompt = f"""Audit this driving state for regulatory compliance.

Current frame data:
{json.dumps(frame_data, indent=2, default=str)}

Ego vehicle state:
{json.dumps(ego_state, indent=2, default=str)}

Applicable regulations:
{json.dumps(regs, indent=2)}

Check for:
1. Speed limit compliance
2. Traffic signal obedience
3. Safe following distance
4. Lane discipline
5. Right-of-way rules

Output JSON:
{{
    "compliant": true/false,
    "violations": [
        {{"type": "violation_type", "description": "details", "severity": "high/medium/low"}}
    ],
    "warnings": [
        {{"type": "warning_type", "description": "details"}}
    ],
    "speed_compliance": true/false,
    "signal_compliance": true/false,
    "lane_discipline": true/false,
    "following_distance_safe": true/false
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return ComplianceReport(
                timestamp=frame_data.get('timestamp', 0),
                compliant=result.get('compliant', True),
                violations=result.get('violations', []),
                warnings=result.get('warnings', []),
                speed_compliance=result.get('speed_compliance', True),
                signal_compliance=result.get('signal_compliance', True),
                lane_discipline=result.get('lane_discipline', True),
                following_distance_safe=result.get('following_distance_safe', True)
            )
        except Exception as e:
            return ComplianceReport(
                timestamp=frame_data.get('timestamp', 0),
                compliant=True,
                violations=[{"type": "error", "description": str(e), "severity": "low"}],
                warnings=[],
                speed_compliance=True,
                signal_compliance=True,
                lane_discipline=True,
                following_distance_safe=True
            )

    # ========================================================================
    # Feature 7: Training Data Quality Scorer
    # ========================================================================

    def score_training_data(
        self,
        clip_analysis: Dict,
        model_requirements: Optional[Dict] = None
    ) -> TrainingDataScore:
        """
        Evaluate a clip's value for training autonomous driving models.

        Args:
            clip_analysis: Full analysis of a video clip
            model_requirements: Specific model training requirements

        Returns:
            TrainingDataScore with quality metrics
        """
        prompt = f"""Evaluate this driving clip's value for training autonomous driving models.

Clip analysis:
{json.dumps(clip_analysis, indent=2, default=str)}

Model requirements:
{json.dumps(model_requirements or {}, indent=2)}

Score (1-10) on:
1. Scenario rarity (common=1, rare edge case=10)
2. Perception challenge (easy=1, difficult=10)
3. Decision complexity (simple=1, nuanced=10)
4. Label quality (ambiguous=1, clear=10)
5. Sensor coverage (partial=1, complete=10)

Output JSON:
{{
    "overall_score": 7.5,
    "scenario_rarity": 8,
    "perception_challenge": 6,
    "decision_complexity": 7,
    "label_quality": 9,
    "sensor_coverage": 7,
    "recommended_models": ["Which model components would benefit"],
    "labeling_priority": "high/medium/low",
    "similar_scenarios_needed": ["What similar scenarios to collect"]
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return TrainingDataScore(
                clip_id=clip_analysis.get('clip_id', 'unknown'),
                overall_score=result.get('overall_score', 5.0),
                scenario_rarity=result.get('scenario_rarity', 5.0),
                perception_challenge=result.get('perception_challenge', 5.0),
                decision_complexity=result.get('decision_complexity', 5.0),
                label_quality=result.get('label_quality', 5.0),
                sensor_coverage=result.get('sensor_coverage', 5.0),
                recommended_models=result.get('recommended_models', []),
                labeling_priority=result.get('labeling_priority', 'medium'),
                similar_scenarios_needed=result.get('similar_scenarios_needed', [])
            )
        except Exception as e:
            return TrainingDataScore(
                clip_id=clip_analysis.get('clip_id', 'unknown'),
                overall_score=0,
                scenario_rarity=0,
                perception_challenge=0,
                decision_complexity=0,
                label_quality=0,
                sensor_coverage=0,
                recommended_models=[],
                labeling_priority="error",
                similar_scenarios_needed=[]
            )

    # ========================================================================
    # Feature 8: Counterfactual Analysis
    # ========================================================================

    def analyze_counterfactual(
        self,
        frame_data: Dict,
        counterfactual_condition: str
    ) -> CounterfactualResult:
        """
        Explore "what if" scenarios.

        Args:
            frame_data: Current frame data
            counterfactual_condition: The hypothetical change

        Returns:
            CounterfactualResult with predicted outcome
        """
        prompt = f"""Perform counterfactual analysis on this driving scenario.

Current scenario:
{json.dumps(frame_data, indent=2, default=str)}

Counterfactual condition: "{counterfactual_condition}"

Analyze what would happen if this condition were true.

Output JSON:
{{
    "original_scenario": "Brief description of original situation",
    "counterfactual_condition": "{counterfactual_condition}",
    "predicted_outcome": "What would likely happen",
    "risk_change": "How risk would change (increase/decrease/same)",
    "safety_margin_impact": "Impact on safety margins",
    "recommended_response": "How the truck should respond in this counterfactual"
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            result = json.loads(response.text)

            return CounterfactualResult(
                original_scenario=result.get('original_scenario', ''),
                counterfactual_condition=result.get('counterfactual_condition', counterfactual_condition),
                predicted_outcome=result.get('predicted_outcome', ''),
                risk_change=result.get('risk_change', 'unknown'),
                safety_margin_impact=result.get('safety_margin_impact', ''),
                recommended_response=result.get('recommended_response', '')
            )
        except Exception as e:
            return CounterfactualResult(
                original_scenario="Error",
                counterfactual_condition=counterfactual_condition,
                predicted_outcome=f"Analysis failed: {str(e)}",
                risk_change="unknown",
                safety_margin_impact="",
                recommended_response=""
            )

    # ========================================================================
    # Feature 9: Natural Language to Scenario Query
    # ========================================================================

    def parse_scenario_query(
        self,
        natural_query: str,
        available_filters: Optional[List[str]] = None
    ) -> Dict:
        """
        Convert natural language query to structured scenario search.

        Args:
            natural_query: User's natural language query
            available_filters: Available filter options

        Returns:
            Structured query for scenario search
        """
        default_filters = [
            "object_type", "weather", "time_of_day", "road_type",
            "event_type", "risk_level", "speed_range", "visibility",
            "traffic_density", "location_type"
        ]
        filters = available_filters or default_filters

        prompt = f"""Convert this natural language query into a structured scenario search:

Query: "{natural_query}"

Available filter fields:
{json.dumps(filters, indent=2)}

Output JSON:
{{
    "interpreted_intent": "What the user is looking for",
    "structured_query": {{
        "filters": {{
            "object_type": ["car", "motorcycle"],
            "event_type": ["near_miss", "hard_brake"],
            "risk_level": ["high", "critical"],
            ...
        }},
        "time_range": {{"start": null, "end": null}},
        "sort_by": "relevance/time/risk",
        "keywords": ["additional search keywords"]
    }},
    "suggested_refinements": ["Ways to narrow the search"]
}}
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            return json.loads(response.text)
        except Exception as e:
            return {
                "error": str(e),
                "interpreted_intent": natural_query,
                "structured_query": {"keywords": natural_query.split()}
            }

    # ========================================================================
    # Feature 10: Continuous Safety Monitor
    # ========================================================================

    def monitor_safety(
        self,
        frame_data: Dict,
        ego_state: Dict,
        alert_thresholds: Optional[Dict] = None
    ) -> List[SafetyAlert]:
        """
        Continuous safety monitoring with alerts.

        Args:
            frame_data: Current frame data
            ego_state: Ego vehicle state
            alert_thresholds: Custom alert thresholds

        Returns:
            List of safety alerts (if any)
        """
        self._add_to_context(frame_data)

        default_thresholds = {
            "ttc_critical": 2.0,  # seconds
            "ttc_warning": 5.0,
            "following_distance_min": 2.0,  # seconds
            "speed_over_limit": 10,  # km/h over
            "pedestrian_in_road": True,
            "visibility_min": 50  # meters
        }
        thresholds = alert_thresholds or default_thresholds

        prompt = f"""Analyze this driving state for safety concerns.

Current frame:
{json.dumps(frame_data, indent=2, default=str)}

Ego state:
{json.dumps(ego_state, indent=2, default=str)}

Recent context:
{self._get_context_summary()}

Alert thresholds:
{json.dumps(thresholds, indent=2)}

Check for:
1. Time-to-collision risks
2. Following distance too close
3. Pedestrians in road
4. Objects in blind spots
5. Weather/visibility hazards
6. Speed violations
7. Anomalous behavior patterns
8. Sensor degradation

Output JSON array of alerts:
[{{
    "alert_type": "type of alert",
    "severity": "info/warning/critical",
    "description": "What's happening",
    "recommended_action": "What to do",
    "auto_response": "Automatic response if any (brake, alert_driver, etc.)"
}}]

Return empty array [] if no alerts needed.
"""

        try:
            response = self.model.generate_content(prompt, generation_config=self.json_config)
            results = json.loads(response.text)

            alerts = []
            for r in results:
                alerts.append(SafetyAlert(
                    timestamp=frame_data.get('timestamp', 0),
                    alert_type=r.get('alert_type', 'unknown'),
                    severity=r.get('severity', 'info'),
                    description=r.get('description', ''),
                    recommended_action=r.get('recommended_action', ''),
                    auto_response=r.get('auto_response')
                ))

            return alerts
        except Exception as e:
            return [SafetyAlert(
                timestamp=frame_data.get('timestamp', 0),
                alert_type="system_error",
                severity="warning",
                description=f"Safety monitoring error: {str(e)}",
                recommended_action="Manual oversight recommended",
                auto_response=None
            )]

    # ========================================================================
    # Convenience method for full analysis
    # ========================================================================

    def full_analysis(
        self,
        frame_data: Dict,
        ego_state: Optional[Dict] = None,
        include_commentary: bool = True,
        include_trajectories: bool = True,
        include_compliance: bool = True,
        include_safety: bool = True
    ) -> Dict:
        """
        Perform comprehensive analysis of a frame.

        Returns dict with all requested analysis components.
        """
        result = {
            "timestamp": frame_data.get("timestamp", 0),
            "frame_idx": frame_data.get("frame_idx", 0)
        }

        ego = ego_state or {}

        if include_commentary:
            commentary = self.generate_copilot_commentary(frame_data, ego)
            result["commentary"] = asdict(commentary)

        if include_trajectories:
            trajectories = self.predict_trajectories(frame_data)
            result["trajectory_predictions"] = [asdict(t) for t in trajectories]

        if include_compliance:
            compliance = self.audit_compliance(frame_data, ego)
            result["compliance"] = asdict(compliance)

        if include_safety:
            alerts = self.monitor_safety(frame_data, ego)
            result["safety_alerts"] = [asdict(a) for a in alerts]

        return result


# ============================================================================
# Convenience functions for direct use
# ============================================================================

def get_reasoning_engine(api_key: Optional[str] = None) -> GeminiReasoningEngine:
    """Get a reasoning engine instance"""
    key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("API key required. Set GOOGLE_API_KEY or pass api_key parameter.")
    return GeminiReasoningEngine(api_key=key)


# ============================================================================
# CLI Interface
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gemini Reasoning Engine")
    parser.add_argument("--api_key", help="Google AI API key")
    parser.add_argument("--labels_file", required=True, help="Path to preprocessor output JSON")
    parser.add_argument("--output", required=True, help="Output path for analysis")
    parser.add_argument("--frame_idx", type=int, default=0, help="Frame index to analyze")
    parser.add_argument("--feature", choices=[
        "commentary", "trajectory", "compliance", "safety", "full"
    ], default="full", help="Feature to demonstrate")

    args = parser.parse_args()

    # Load API key
    api_key = args.api_key or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: API key required. Set GOOGLE_API_KEY or use --api_key")
        exit(1)

    # Load labels
    with open(args.labels_file) as f:
        labels = json.load(f)

    frame_labels = labels.get("frame_labels", [])
    if args.frame_idx >= len(frame_labels):
        print(f"Error: Frame index {args.frame_idx} out of range (max: {len(frame_labels)-1})")
        exit(1)

    frame_data = frame_labels[args.frame_idx]

    # Initialize engine
    engine = GeminiReasoningEngine(api_key=api_key)

    # Run analysis
    if args.feature == "full":
        result = engine.full_analysis(frame_data)
    elif args.feature == "commentary":
        result = asdict(engine.generate_copilot_commentary(frame_data))
    elif args.feature == "trajectory":
        result = [asdict(t) for t in engine.predict_trajectories(frame_data)]
    elif args.feature == "compliance":
        result = asdict(engine.audit_compliance(frame_data, {}))
    elif args.feature == "safety":
        result = [asdict(a) for a in engine.monitor_safety(frame_data, {})]

    # Save output
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2, default=str)

    print(f"Analysis saved to: {args.output}")
    print(json.dumps(result, indent=2, default=str))
