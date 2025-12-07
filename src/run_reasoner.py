from src.recommendation_report import build_final_report
from src.llm_reasoner import generate_recommendation


def run():
    report = build_final_report()
    user_profile = report["user_profile"]

    print("=== RAW STRUCTURED REPORT ===")
    print(report)

    # Example: fix explanation mode for CLI testing
    user_profile["explanation_mode"] = "Technical"

    print("\n=== LLM JSON RECOMMENDATION ===")
    llm_out = generate_recommendation(report, user_profile)
    print(llm_out)


if __name__ == "__main__":
    run()
