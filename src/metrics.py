from rouge_score import rouge_scorer
try:
    import bert_score as bs
except ImportError:
    bs = None


_rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def compute_rouge(reference, hypothesis):
    scores = _rouge.score(reference, hypothesis)
    return {
        "rouge1_f": round(scores["rouge1"].fmeasure, 4),
        "rouge2_f": round(scores["rouge2"].fmeasure, 4),
        "rougeL_f": round(scores["rougeL"].fmeasure, 4),
    }


def compute_bertscore(reference, hypothesis):
    if bs is None:
        raise ImportError(
            "bert_score is not installed. Install it with: pip install bert-score"
        )
    P, R, F = bs.score(
        [hypothesis], [reference],
        lang="en",
        model_type="distilbert-base-uncased",
        verbose=False,
    )
    return {
        "bertscore_p": round(P[0].item(), 4),
        "bertscore_r": round(R[0].item(), 4),
        "bertscore_f": round(F[0].item(), 4),
    }


if __name__ == "__main__":
    ref  = "Patient has hypertension and diabetes. Started on aspirin."
    hyp  = "Patient has hypertension. Started on aspirin and lisinopril."
    print("ROUGE:",     compute_rouge(ref, hyp))
    if bs is None:
        print("BERTScore: skipped (bert-score not installed; run: pip install bert-score)")
    else:
        print("BERTScore:", compute_bertscore(ref, hyp))
