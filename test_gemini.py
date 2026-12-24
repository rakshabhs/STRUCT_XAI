"""Standalone Gemini API connectivity/smoke test.

Run BEFORE the full experiment to confirm the new API key and model work:

    python test_gemini.py
    python test_gemini.py --model gemini-3.6-flash

Requires GEMINI_API_KEY (or GOOGLE_API_KEY) to be set in the environment.
This script never hard-codes a key and never prints a full key.
"""
import os
import sys
import argparse

from google import genai
from google.genai import types as genai_types

from config import DEFAULT_GEMINI_MODEL


def main():
    parser = argparse.ArgumentParser(description="Gemini API connectivity test")
    parser.add_argument("--model", type=str, default=None,
                        help="Overrides config.DEFAULT_GEMINI_MODEL / GEMINI_MODEL env var.")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
    print(f"[Gemini] API key loaded: {'yes' if api_key else 'no'}")
    if not api_key:
        print("[Gemini] Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running this test.")
        sys.exit(1)

    model = args.model or DEFAULT_GEMINI_MODEL
    print(f"[Gemini] Model: {model}")

    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=60000),
    )
    import time
    try:
        for attempt in range(6):          # 503 "high demand" is temporary -> retry
            try:
                response = client.models.generate_content(model=model, contents="Say exactly: Gemini API is working.")
                break
            except Exception as e:
                if attempt == 5 or not any(c in str(e) for c in ("503", "429", "UNAVAILABLE", "timed out")):
                    raise
                print(f"[Gemini] temporary error ({str(e)[:60]}...), retry {attempt+1}/5 in {5*(attempt+1)}s")
                time.sleep(5 * (attempt + 1))
        text = (response.text or "").strip()
        if not text:
            print("[Gemini] Live API test: FAILED (empty response body)")
            sys.exit(1)
        print("[Gemini] Live API test: SUCCESS")
        print(f"[Gemini] Response: {text}")
    except Exception as e:
        print(f"[Gemini] Live API test: FAILED ({type(e).__name__}: {e})")
        sys.exit(1)


if __name__ == "__main__":
    main()
