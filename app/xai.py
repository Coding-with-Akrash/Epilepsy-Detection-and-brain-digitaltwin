"""Offline explainable AI for EEG epilepsy detection output.

Integrates the local XAI stack in the sibling ``XAI`` folder (Portable AI
Chat Server -> Ollama / llama.cpp) to explain whether this system's output
is POSITIVE (epilepsy/seizure detected) or NEGATIVE (healthy/normal).

Falls back to a deterministic rule-based explanation when the local LLM is
not reachable, so predictions are never blocked.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Offline XAI endpoints, in order of preference:
# 1. Portable chat server in the XAI folder (proxies Ollama on 11434 or
#    llama.cpp on 8080).
# 2. Ollama directly.
XAI_BASE_URLS = [
    "http://127.0.0.1:3333/ollama",
    "http://127.0.0.1:11434",
]
XAI_MODEL = "llama3.2"
REQUEST_TIMEOUT = 15

CLASS_NAMES = {
    0: "Healthy",
    1: "Generalized Seizure",
    2: "Focal Seizure",
    3: "Seizure Event",
}

SEIZURE_CLASSES = {1, 2, 3}

SYSTEM_PROMPT = (
    "You are an offline medical explainability assistant. "
    "You only explain the output of an EEG epilepsy detection system. "
    "State clearly whether the result is POSITIVE (epilepsy/seizure detected) "
    "or NEGATIVE (healthy/normal), using the class probabilities and confidence. "
    "Keep it short, objective, and clinical. Do not diagnose or give treatment "
    "advice; advise confirming results with a neurologist."
)


def _post_chat(base_url: str, model: str, messages: List[Dict[str, str]]) -> Optional[str]:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 300},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            body = resp.read().decode("utf-8")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        logger.warning("XAI LLM unavailable at %s: %s", url, exc)
        return None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return body.strip() or None
    if isinstance(parsed, dict):
        message = parsed.get("message") or {}
        return message.get("content") or parsed.get("response") or None
    return None


def _call_xai_llm(prompt: str) -> Optional[str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for base in XAI_BASE_URLS:
        text = _post_chat(base, XAI_MODEL, messages)
        if text:
            return text.strip()
    return None


def _is_positive(result: Dict[str, Any]) -> bool:
    if result.get("epilepsy_test"):
        return bool(result.get("prediction_class") == 1)
    return int(result.get("prediction_class", -1)) in SEIZURE_CLASSES


def _rule_based_explanation(result: Dict[str, Any]) -> str:
    pred_class = int(result.get("prediction_class", -1))
    pred_name = result.get("prediction_name", "Unknown")
    confidence = result.get("confidence", 0)
    probs = result.get("class_probabilities") or {}
    detailed = result.get("detailed_probs") or {}
    is_ep_test = bool(result.get("epilepsy_test"))

    lines: List[str] = []
    verdict = "POSITIVE" if _is_positive(result) else "NEGATIVE"
    lines.append(f"System verdict: {verdict} - {pred_name} (confidence {confidence}%).")

    if is_ep_test:
        lines.append(
            "Binary epilepsy test: Healthy "
            f"{probs.get('Healthy', 0)}% vs Epilepsy {probs.get('Epilepsy', 0)}%. "
            + (
                "Epilepsy probability exceeds healthy probability."
                if _is_positive(result)
                else "Healthy probability exceeds epilepsy probability."
            )
        )
    else:
        ranked = sorted(detailed.items(), key=lambda kv: kv[1], reverse=True)
        top = ", ".join(f"{name} {p}%" for name, p in ranked[:3])
        lines.append(f"Class distribution: {top}.")
        if pred_class in SEIZURE_CLASSES:
            lines.append(
                f"A seizure-related class ({pred_name}) was predicted, so the output is positive."
            )
        else:
            lines.append(
                "Healthy (Class 0) was predicted, so the output is negative."
            )

    lines.append(
        "This explanation is generated from the model's output probabilities only; "
        "it is not a medical diagnosis. Please confirm with a neurologist."
    )
    return " ".join(lines)


def explain_prediction(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``{"explanation", "verdict", "source"}`` for a prediction result.

    ``verdict`` is ``"positive"`` when the model output indicates epilepsy/a
    seizure, otherwise ``"negative"`` (healthy). ``source`` is ``"llm"`` when
    the offline XAI LLM produced the text, otherwise ``"fallback"``.
    """
    verdict = "positive" if _is_positive(result) else "negative"

    feature_vals = result.get("feature_values") or []
    feature_names = result.get("feature_names") or []
    features_summary = ""
    if feature_vals:
        pairs = [f"{n}={v}" for n, v in zip(feature_names, feature_vals)]
        features_summary = " Input features: " + ", ".join(pairs) + "."

    probs = result.get("class_probabilities") or {}
    detailed = result.get("detailed_probs") or {}
    probs_summary = ""
    if probs:
        probs_summary = " Class probabilities: " + ", ".join(
            f"{k} {v}%" for k, v in probs.items()
        ) + "."
    elif detailed:
        probs_summary = " Detailed probabilities: " + ", ".join(
            f"{k} {v}%" for k, v in detailed.items()
        ) + "."

    prompt = (
        "EEG epilepsy detection output to explain:\n"
        f"- Prediction: {result.get('prediction_name')} "
        f"(class {result.get('prediction_class')})\n"
        f"- Confidence: {result.get('confidence')}%\n"
        f"- Binary epilepsy test: {bool(result.get('epilepsy_test'))}\n"
        f"{probs_summary}{features_summary}\n"
        f"Source: {result.get('source')}\n\n"
        "Explain in 2-4 sentences whether this output is POSITIVE "
        "(epilepsy/seizure detected) or NEGATIVE (healthy/normal). "
        "Reference the probabilities. Do not give medical advice."
    )

    llm_text = _call_xai_llm(prompt)
    if llm_text:
        return {"explanation": llm_text, "verdict": verdict, "source": "llm"}

    logger.info("Using rule-based XAI fallback (local LLM unreachable)")
    return {
        "explanation": _rule_based_explanation(result),
        "verdict": verdict,
        "source": "fallback",
    }
