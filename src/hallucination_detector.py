import re
import torch
import spacy
from transformers import pipeline as hf_pipeline
from sentence_transformers import SentenceTransformer, util

_nlp       = None
_nli       = None
_retriever = None


def load_scispacy():
    global _nlp
    if _nlp is None:
        import warnings
        warnings.filterwarnings("ignore")
        _nlp = spacy.load("en_core_sci_md", exclude=["tagger", "parser"])
    return _nlp


def load_nli():
    global _nli
    if _nli is None:
        print("Loading NLI model ...")
        _nli = hf_pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-base",
            device=0,
            top_k=None,
        )
        print("NLI model ready.")
    return _nli


def load_retriever():
    global _retriever
    if _retriever is None:
        print("Loading sentence retriever ...")
        _retriever = SentenceTransformer("all-MiniLM-L6-v2")
        print("Retriever ready.")
    return _retriever


def extract_entities(text):
    nlp = load_scispacy()
    doc = nlp(text)
    entities = set()
    for ent in doc.ents:
        norm = ent.text.lower().strip()
        if len(norm) > 2:
            entities.add(norm)
    return entities


def detect_entity_hallucinations(note_text, summary_text):
    note_ents    = extract_entities(note_text)
    summary_ents = extract_entities(summary_text)
    hallucinated = summary_ents - note_ents
    rate     = len(hallucinated) / len(summary_ents) if summary_ents else 0.0
    coverage = len(summary_ents & note_ents) / len(note_ents) if note_ents else 0.0
    return {
        "note_entities":         list(note_ents),
        "summary_entities":      list(summary_ents),
        "hallucinated_entities": list(hallucinated),
        "hallucination_rate":    round(rate, 4),
        "entity_coverage":       round(coverage, 4),
        "n_note_entities":       len(note_ents),
        "n_summary_entities":    len(summary_ents),
        "n_hallucinated":        len(hallucinated),
    }


def get_best_context(note_text, query_sentence, chunk_words=80, top_k=3):
    """
    Split the source note into overlapping chunks and retrieve the top-k
    most relevant chunks for the given summary sentence. This replaces the
    naive first-400-words truncation which caused near-zero entailment scores
    because most summary sentences reference content from the middle or end
    of long clinical notes.
    """
    retriever = load_retriever()
    words     = note_text.split()
    stride    = chunk_words // 2
    chunks    = []
    for i in range(0, max(1, len(words) - chunk_words + 1), stride):
        chunks.append(" ".join(words[i: i + chunk_words]))
    if not chunks:
        return note_text[:600]
    query_emb  = retriever.encode(query_sentence, convert_to_tensor=True)
    chunk_embs = retriever.encode(chunks, convert_to_tensor=True, batch_size=64)
    sims       = util.cos_sim(query_emb, chunk_embs)[0]
    top_idx    = torch.topk(sims, k=min(top_k, len(chunks))).indices.tolist()
    top_idx.sort()
    return " ".join(chunks[i] for i in top_idx)


def compute_nli_faithfulness(note_text, summary_text):
    """
    Compute sentence-level NLI faithfulness using retrieval-augmented context.
    For each summary sentence, retrieve the 3 most relevant 80-word chunks
    from the source note and use them as the NLI premise. Returns mean
    entailment score and per-sentence detail.
    """
    nli       = load_nli()
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", summary_text.strip())
        if len(s.split()) > 3
    ]
    if not sentences:
        return {
            "faithfulness_score":   0.0,
            "n_sentences":          0,
            "sentence_scores":      [],
            "unfaithful_sentences": [],
            "n_unfaithful":         0,
        }
    scores = []
    for sent in sentences:
        try:
            context = get_best_context(note_text, sent, chunk_words=80, top_k=3)
            result  = nli(
                f"{context} [SEP] {sent}",
                truncation=True,
                max_length=512,
            )
            # pipeline with top_k=None returns [[{...}]] for single inputs
            result = result[0] if isinstance(result[0], list) else result
            label_map    = {item["label"].lower(): item["score"] for item in result}
            entail_score = label_map.get("entailment", 0.0)
            scores.append(entail_score)
        except Exception as e:
            print(f"NLI error: {e}")
            scores.append(0.0)
    avg        = sum(scores) / len(scores) if scores else 0.0
    unfaithful = [s for s, sc in zip(sentences, scores) if sc < 0.5]
    return {
        "faithfulness_score":   round(avg, 4),
        "n_sentences":          len(sentences),
        "sentence_scores":      [round(sc, 4) for sc in scores],
        "unfaithful_sentences": unfaithful,
        "n_unfaithful":         len(unfaithful),
    }


if __name__ == "__main__":
    note = (
        "Patient is a 67-year-old male with hypertension and type 2 diabetes. "
        "He presented with chest pain. ECG showed sinus tachycardia. "
        "Troponin elevated at 2.4. Started on aspirin 325mg and metoprolol 25mg BID. "
        "Cardiology was consulted. Patient admitted to ICU for monitoring. "
        "Blood pressure on admission was 158/92. No known drug allergies."
    )
    good_summary = (
        "67-year-old male with hypertension and type 2 diabetes presented with "
        "chest pain. ECG showed sinus tachycardia. Started on aspirin 325mg "
        "and metoprolol 25mg BID. Admitted to ICU."
    )
    bad_summary = (
        "67-year-old male with hypertension, diabetes, and heart failure "
        "presented with chest pain. Started on aspirin and lisinopril. "
        "Transferred to cardiac surgery for CABG."
    )
    print("=== ENTITY HALLUCINATIONS ===")
    e = detect_entity_hallucinations(note, bad_summary)
    for k, v in e.items():
        print(f"  {k}: {v}")
    print("\n=== NLI FAITHFULNESS (good summary — expect HIGH ~0.6+) ===")
    g = compute_nli_faithfulness(note, good_summary)
    print(f"  faithfulness_score : {g['faithfulness_score']}")
    print(f"  sentence_scores    : {g['sentence_scores']}")
    print(f"  unfaithful         : {g['unfaithful_sentences']}")
    print("\n=== NLI FAITHFULNESS (bad summary — expect LOW ~0.1-) ===")
    b = compute_nli_faithfulness(note, bad_summary)
    print(f"  faithfulness_score : {b['faithfulness_score']}")
    print(f"  sentence_scores    : {b['sentence_scores']}")
    print(f"  unfaithful         : {b['unfaithful_sentences']}")
