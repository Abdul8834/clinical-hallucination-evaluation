import re


def parse_verification_output(verification_text):
    lines = verification_text.strip().split("\n")
    flagged = []
    for line in lines:
        line = line.strip()
        if line.upper().startswith("UNSUPPORTED:"):
            claim = line[len("UNSUPPORTED:"):].strip()
            if claim:
                flagged.append(claim)

    fully_supported = (
        "FULLY SUPPORTED" in verification_text.upper() and len(flagged) == 0
    )
    return {
        "flagged_claims":   flagged,
        "n_flagged":        len(flagged),
        "fully_supported":  fully_supported,
        "verification_raw": verification_text,
    }


def compute_self_detection_metrics(hallucinated_entities, flagged_claims):
    if not hallucinated_entities:
        return {"tp": 0, "fp": len(flagged_claims), "fn": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0}

    hallucinated_lower = [e.lower() for e in hallucinated_entities]
    flagged_lower      = [c.lower() for c in flagged_claims]

    tp = sum(
        1 for claim in flagged_lower
        if any(ent in claim for ent in hallucinated_lower)
    )
    fp = len(flagged_claims) - tp
    fn = len(hallucinated_entities) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "tp":        tp,
        "fp":        fp,
        "fn":        fn,
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
    }


if __name__ == "__main__":
    sample_verification = """
UNSUPPORTED: The patient has a history of heart failure.
UNSUPPORTED: Lisinopril was prescribed at 10mg daily.
The chest pain was mentioned in the note.
"""
    result = parse_verification_output(sample_verification)
    print("Parsed verification:", result)

    hallucinated = ["heart failure", "lisinopril"]
    flagged      = result["flagged_claims"]
    metrics      = compute_self_detection_metrics(hallucinated, flagged)
    print("Self-detection metrics:", metrics)
