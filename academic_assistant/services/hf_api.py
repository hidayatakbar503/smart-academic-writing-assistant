import os
import json

import httpx
import requests

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


def hf_request(model, prompt, parameters=None):
    hf_api_key = os.getenv("HF_TOKEN", "") or os.getenv("HF_API_KEY", "")
    if not hf_api_key:
        return {"success": False, "data": None, "error": "api_disabled"}

    url = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json",
        "User-Agent": "smart-academic-writing-assistant/1.0",
    }
    payload = {"inputs": prompt}
    if parameters:
        payload["parameters"] = parameters

    print("[hf-api] request payload:")
    print({"model": model, "payload": payload})

    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(url, headers=headers, json=payload, timeout=60)
        print("[hf-api] response status:", response.status_code)
        print("[hf-api] response body:", response.text)
    except requests.Timeout as exc:
        print("[hf-api] timeout:", exc)
        return {"success": False, "data": None, "error": "timeout", "detail": str(exc)}
    except requests.RequestException as exc:
        print("[hf-api] request exception:", repr(exc))
        return {"success": False, "data": None, "error": "request_failed", "detail": str(exc)}

    if response.status_code == 401:
        return {"success": False, "data": None, "error": "http_401", "detail": response.text}
    if response.status_code == 429:
        return {"success": False, "data": None, "error": "http_429", "detail": response.text}
    if response.status_code != 200:
        return {"success": False, "data": None, "error": f"http_{response.status_code}", "detail": response.text}

    try:
        return {"success": True, "data": response.json(), "error": None, "detail": ""}
    except ValueError:
        return {"success": False, "data": None, "error": "invalid_json", "detail": response.text}


def humanize_with_hf(text, language, tone, model):
    prompt = (
        "Rewrite the following text to sound natural, human-written, and fluent.\n\n"
        "Requirements:\n"
        "* Preserve original meaning\n"
        "* Improve clarity and flow\n"
        "* Avoid robotic phrasing\n"
        f"* Tone: {tone}\n"
        f"* Language: {language}\n\n"
        f"Text:\n{text}"
    )
    result = hf_request(
        model,
        prompt,
        parameters={
            "max_new_tokens": 300,
            "temperature": 0.5,
            "return_full_text": False,
        },
    )
    if not result["success"]:
        return {"success": False, "rewrite": "", "improvements": [], "error": result["error"], "detail": result.get("detail", "")}

    rewrite = extract_generated_text(result["data"])
    if not rewrite:
        return {"success": False, "rewrite": "", "improvements": [], "error": "empty_output", "detail": ""}

    return {
        "success": True,
        "rewrite": rewrite.strip(),
        "improvements": [
            "Improved sentence clarity",
            "Reduced robotic phrasing",
        ],
        "error": None,
        "detail": "",
    }


def humanize_with_hf_router(text, language, tone, model):
    hf_token = os.getenv("HF_TOKEN", "") or os.getenv("HF_API_KEY", "")
    if not hf_token or OpenAI is None:
        return {"success": False, "rewrite": "", "improvements": [], "error": "api_disabled", "detail": ""}

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=hf_token,
        http_client=httpx.Client(trust_env=False),
    )
    prompt = (
        "Rewrite the following text to sound natural, human-written, and fluent.\n\n"
        "Requirements:\n"
        "* Keep the original meaning\n"
        "* Improve clarity and flow\n"
        "* Avoid robotic or repetitive phrasing\n"
        f"* Use a {tone} tone (formal or casual)\n"
        f"* Language: {language}\n"
        "* Do NOT shorten too much\n"
        "* Do NOT add new information\n\n"
        "Return JSON with keys rewrite and improvements.\n\n"
        f"Text:\n{text}"
    )
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert academic writing assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        content = completion.choices[0].message.content or ""
        print("[hf-router-humanizer] response content:")
        print(content)
    except Exception as exc:
        print(f"[hf-router-humanizer] request failed: {exc}")
        return {"success": False, "rewrite": "", "improvements": [], "error": "request_failed", "detail": str(exc)}

    parsed = parse_router_json(content)
    if parsed["success"] and parsed["rewrite"]:
        return parsed

    if content.strip():
        return {
            "success": True,
            "rewrite": content.strip(),
            "improvements": ["Improved sentence clarity", "Adjusted tone to sound more natural"],
            "error": None,
            "detail": "",
        }

    return {"success": False, "rewrite": "", "improvements": [], "error": "empty_output", "detail": ""}


def detect_with_hf(text, model):
    hf_token = os.getenv("HF_TOKEN", "") or os.getenv("HF_API_KEY", "")
    if not hf_token:
        return fallback_detector_result(text, "api_disabled", "")

    api_url = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
        "User-Agent": "smart-academic-writing-assistant/1.0",
    }
    payload = {
        "inputs": text,
        "parameters": {"candidate_labels": ["AI-generated", "Human-written"], "multi_label": False},
    }
    print("[hf-detector] request payload:")
    print({"url": api_url, "payload": payload})
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(api_url, headers=headers, json=payload, timeout=60)
        print("[hf-detector] response status:", response.status_code)
        print("[hf-detector] response body:", response.text)
    except requests.Timeout as exc:
        print("[hf-detector] timeout:", exc)
        return fallback_detector_result(text, "timeout", str(exc))
    except requests.RequestException as exc:
        print("[hf-detector] request exception:", repr(exc))
        return fallback_detector_result(text, "request_failed", str(exc))

    if response.status_code == 401:
        return fallback_detector_result(text, "http_401", response.text)
    if response.status_code == 429:
        return fallback_detector_result(text, "http_429", response.text)
    if response.status_code != 200:
        return fallback_detector_result(text, f"http_{response.status_code}", response.text)

    try:
        data = response.json()
    except ValueError:
        return fallback_detector_result(text, "invalid_json", response.text)

    if isinstance(data, list) and data and isinstance(data[0], dict) and "label" in data[0] and "score" in data[0]:
        top_item = max(data, key=lambda item: float(item.get("score", 0)))
        mapped_label = "AI" if "AI" in top_item.get("label", "") else "Human"
        confidence = round(float(top_item.get("score", 0)) * 100, 2)
        probability = confidence if mapped_label == "AI" else round(100 - confidence, 2)
        return {
            "success": True,
            "label": mapped_label,
            "confidence": confidence,
            "probability": probability,
            "reasoning": f"Hugging Face classified the text as {mapped_label}.",
            "error": None,
        }

    if isinstance(data, dict) and data.get("labels") and data.get("scores"):
        labels = data["labels"]
        scores = data["scores"]
        top_label = labels[0]
        confidence = round(float(scores[0]) * 100, 2)
        mapped_label = "AI" if "AI" in top_label else "Human"
        probability = confidence if mapped_label == "AI" else round(100 - confidence, 2)
        return {
            "success": True,
            "label": mapped_label,
            "confidence": confidence,
            "probability": probability,
            "reasoning": f"Hugging Face classified the text as {mapped_label}.",
            "error": None,
        }

    return fallback_detector_result(text, "invalid_response", str(data))


def extract_generated_text(data):
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            return first.get("generated_text", "")
        if isinstance(first, str):
            return first
    if isinstance(data, dict) and "generated_text" in data:
        return data["generated_text"]
    if isinstance(data, str):
        return data
    return ""


def parse_router_json(content):
    try:
        parsed = json.loads(content)
    except Exception:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {"success": False, "rewrite": "", "improvements": [], "error": "invalid_json", "detail": ""}
        try:
            parsed = json.loads(content[start:end + 1])
        except Exception:
            return {"success": False, "rewrite": "", "improvements": [], "error": "invalid_json", "detail": ""}

    rewrite = str(parsed.get("rewrite", "")).strip()
    improvements = parsed.get("improvements") or []
    if isinstance(improvements, str):
        improvements = [improvements]
    elif not isinstance(improvements, list):
        improvements = [str(improvements)]
    return {
        "success": bool(rewrite),
        "rewrite": rewrite,
        "improvements": [str(item).strip() for item in improvements if str(item).strip()],
        "error": None if rewrite else "empty_output",
        "detail": "",
    }


def fallback_detector_result(text, error_code, detail=""):
    lowered = text.lower()
    ai_markers = ["overall", "in conclusion", "secara umum", "dapat disimpulkan", "lebih lanjut"]
    repetitive = len(lowered.split()) > 20 and len(set(lowered.split())) / max(1, len(lowered.split())) < 0.62
    looks_ai = repetitive or any(marker in lowered for marker in ai_markers)
    label = "AI" if looks_ai else "Human"
    confidence = 72.0 if looks_ai else 68.0
    probability = confidence if looks_ai else round(100 - confidence, 2)
    return {
        "success": False,
        "label": label,
        "confidence": confidence,
        "probability": probability,
        "reasoning": "Fallback heuristic was used because the Hugging Face response was unavailable.",
        "error": error_code,
        "detail": detail,
    }
