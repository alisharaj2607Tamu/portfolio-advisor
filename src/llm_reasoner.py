import json
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL_NAME = "claude-sonnet-4-5-20250929"


def build_prompt(report: dict, user_profile: dict) -> str:
    """
    Build a single big prompt for LLM using the external template and
    appending structured JSON data.
    """
    template_path = Path("src/prompts/recommendation_prompt_claude.txt")
    template = template_path.read_text()

    portfolio_json = json.dumps(report["portfolio"], indent=2)
    sector_json = json.dumps(report["sector_distribution"], indent=2)
    rec_json = json.dumps(report["recommendations"], indent=2)

    # Explanation mode can be added dynamically by UI
    explanation_mode = user_profile.get("explanation_mode", "Beginner")

    final_prompt = (
        template
        + "\n\nEXPLANATION_MODE:\n"
        + explanation_mode
        + "\n\nUSER_PROFILE:\n"
        + json.dumps(user_profile, indent=2)
        + "\n\nPORTFOLIO_ANALYSIS:\n"
        + portfolio_json
        + "\n\nSECTOR_DISTRIBUTION:\n"
        + sector_json
        + "\n\nTOP_RECOMMENDATIONS:\n"
        + rec_json
    )

    return final_prompt


def generate_recommendation(report: dict, user_profile: dict) -> dict:
    """
    Call LLM and ask for a STRICT JSON response as per the prompt template.
    No response_format API is used (for SDK compatibility); we parse JSON from text.
    """
    prompt = build_prompt(report, user_profile)

    resp = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1200,
        temperature=0.4,
        messages=[
            {"role": "user", "content": prompt}
        ],
    )

    raw_text = resp.content[0].text.strip()

    # Strip markdown fences if LLM adds them anyway
    if raw_text.startswith("```"):
        raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    return json.loads(raw_text)
