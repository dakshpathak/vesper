import json
from pathlib import Path

import numpy as np
import pytest

from app.agent.tools import ClinicTools
from app.knowledge.bm25 import BM25Index, stem
from app.knowledge.documents import chunk_markdown, fingerprint, load_directory
from app.knowledge.embeddings import HashingEmbedder
from app.knowledge.evaluate import evaluate
from app.knowledge.retriever import HybridRetriever, reciprocal_rank_fusion
from app.knowledge.store import ChromaVectorStore, MemoryVectorStore
from tests.conftest import now

KB = Path(__file__).resolve().parents[1] / "knowledge"
GOLDEN = Path(__file__).resolve().parents[1] / "evals_retrieval" / "golden.yaml"

DOC = """# Fees
<!-- editor note, must not be indexed -->
## Consultation fees
Dr. Mehta costs 600 rupees. Dr. Khan costs 800 rupees.

## Payment methods
We accept cash, UPI and cards. We do not accept cheques.
"""


def test_chunks_follow_headings_and_skip_comments():
    chunks = chunk_markdown(DOC, "fees.md")
    assert [c.id for c in chunks] == ["fees#consultation-fees", "fees#payment-methods"]
    assert chunks[0].title == "Fees"
    assert "editor note" not in " ".join(c.text for c in chunks)
    assert chunks[1].embed_text.startswith("Fees > Payment methods\n")
    assert chunks[1].citation == "fees.md > Payment methods"


def test_long_sections_split_into_overlapping_sentence_windows():
    body = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_markdown(f"# T\n## Long\n{body}", "t.md", max_chars=200, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.text) <= 230 for c in chunks)
    assert chunks[0].id == "t#long-1"
    # The last sentence of one window opens the next one.
    last = chunks[0].text.split(". ")[-1]
    assert chunks[1].text.startswith(last.rstrip("."))


def test_windows_never_cut_an_abbreviation_from_the_word_after_it():
    # Small windows force a cut near every sentence. A naive split on ". " would end a chunk
    # on "Dr." or "Rs." and start the next with the name or the amount.
    body = ("A visit with Dr. Anil Mehta costs Rs. 600 at the clinic. "
            "Lab reports are ready after 4 p.m. on weekdays. "
            "Dr. Sana Khan sees skin patients in room no. 5 on Fridays.")
    chunks = chunk_markdown(f"# T\n## Fees\n{body}", "t.md", max_chars=60, overlap_sentences=0)
    assert [c.text for c in chunks] == [
        "A visit with Dr. Anil Mehta costs Rs. 600 at the clinic.",
        "Lab reports are ready after 4 p.m. on weekdays.",
        "Dr. Sana Khan sees skin patients in room no. 5 on Fridays.",
    ]


def test_chunk_ids_stay_unique_when_headings_repeat_or_collide():
    body = " ".join(f"Sentence number {i} is here." for i in range(12))
    doc = f"# T\n## Notes\nFirst.\n## Notes\nSecond.\n## Long\n{body}\n## Long 2\nThird."
    chunks = chunk_markdown(doc, "t.md", max_chars=200, overlap_sentences=0)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[:2] == ["t#notes", "t#notes~2"]
    assert "t#long-2" in ids and "t#long-2~2" in ids
    assert [c.text for c in chunks if c.section == "Long 2"] == ["Third."]


def test_fingerprint_changes_with_content_and_model():
    a = chunk_markdown(DOC, "fees.md")
    b = chunk_markdown(DOC.replace("600", "650"), "fees.md")
    assert fingerprint(a, "m1") != fingerprint(b, "m1")
    assert fingerprint(a, "m1") != fingerprint(a, "m2")
    assert fingerprint(a, "m1") == fingerprint(list(a), "m1")


def test_bm25_ranks_exact_terms():
    idx = BM25Index()
    idx.build(["a", "b", "c"], ["we accept upi and cards", "parking in basement",
                                "lipid profile needs fasting"])
    assert idx.search("Do you take UPI?", 3)[0][0] == "a"
    assert idx.search("the and of", 3) == []  # stopwords only


@pytest.mark.parametrize("forms", [
    ("time", "times", "timing", "timings"),
    ("charge", "charges", "charged", "charging"),
    ("price", "prices", "pricing", "priced"),
    ("book", "books", "booked", "booking", "bookings"),
    ("close", "closes", "closed", "closing"),
    ("pharmacy", "pharmacies"),
    ("fee", "fees"),
])
def test_stem_maps_word_forms_together(forms):
    assert len({stem(f) for f in forms}) == 1, {f: stem(f) for f in forms}


@pytest.mark.parametrize("word", ["address", "bus", "fee", "upi", "ring", "need"])
def test_stem_leaves_short_and_double_s_words_alone(word):
    assert stem(word) == word


def test_bm25_matches_across_word_forms():
    idx = BM25Index()
    idx.build(["hours", "fees"], ["Laboratory timings: 7 am to 11 am",
                                  "Consultation charges are 600 rupees"])
    assert idx.search("What is the lab timing?", 2)[0][0] == "hours"
    assert idx.search("Do you charge for a consultation?", 2)[0][0] == "fees"


def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "x", "w"]])
    assert set(fused) == {"x", "y", "z", "w"}
    assert fused["x"] == fused["y"] > fused["z"] > 0


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(128)
    v = e.embed_documents(["hello world", "hello world"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.allclose(v[0], v[1])
    assert e.embed_query("hello world") @ v[0] == pytest.approx(1.0)


def make_retriever(store=None) -> HybridRetriever:
    r = HybridRetriever(HashingEmbedder(), store or MemoryVectorStore(), min_similarity=0.3)
    r.index(load_directory(KB))
    return r


def test_knowledge_base_loads():
    chunks = load_directory(KB)
    ids = {c.id for c in chunks}
    assert {"clinic-info#parking", "fees-and-payments#insurance",
            "lab-and-services#fasting-before-blood-tests"} <= ids
    assert len(ids) == len(chunks), "chunk ids must be unique"


def test_hybrid_search_finds_keyword_answers_with_citations():
    r = make_retriever()
    res = r.search("Do you accept UPI payments?")
    assert res.grounded
    assert res.passages[0].chunk.id == "fees-and-payments#payment-methods"
    assert res.passages[0].as_tool_result()["source"] == "fees-and-payments.md > Payment methods"


def test_gate_returns_nothing_for_unrelated_questions():
    r = make_retriever()
    assert not r.search("quantum chromodynamics lattice gauge").grounded
    assert not r.search("   ").grounded


def test_reindex_is_skipped_when_nothing_changed():
    store = MemoryVectorStore()
    r = make_retriever(store)
    assert r.index(load_directory(KB)) is False
    changed = load_directory(KB)[:-1]
    assert r.index(changed) is True
    assert store.count() == len(changed)


def test_reranker_reorders_and_gates():
    class KeywordReranker:
        model_id = "fake"

        def score(self, query, passages):
            return [0.9 if "Insurance" in p else 0.05 for p in passages]

    r = HybridRetriever(HashingEmbedder(), MemoryVectorStore(), reranker=KeywordReranker())
    r.index(load_directory(KB))
    res = r.search("cashless with Star Health")
    assert [p.chunk.id for p in res.passages] == ["fees-and-payments#insurance"]
    assert res.passages[0].rerank_score == 0.9


def test_chroma_store_round_trip(tmp_path):
    chromadb = pytest.importorskip("chromadb")  # noqa: F841
    store = ChromaVectorStore(str(tmp_path / "chroma"))
    r = make_retriever(store)
    assert store.count() == len(r.chunks)
    # Chroma reports similarity on the same scale as the exact in-memory index.
    q = r.embedder.embed_query("Can I pay by UPI?")
    exact = make_retriever().store.query(q, 3)
    approx = store.query(q, 3)
    assert approx[0][0] == exact[0][0]
    assert approx[0][1] == pytest.approx(exact[0][1], abs=1e-4)
    assert "fees-and-payments#payment-methods" in [
        p.chunk.id for p in r.search("Can I pay by UPI?").passages]
    # A fresh client on the same path sees the stored fingerprint and skips re-embedding.
    again = HybridRetriever(HashingEmbedder(), ChromaVectorStore(str(tmp_path / "chroma")))
    assert again.index(load_directory(KB)) is False


def test_search_knowledge_tool(repo):
    events = []
    tools = ClinicTools(repo, now, publish=events.append, knowledge=make_retriever())
    assert "search_knowledge" in [s["function"]["name"] for s in tools.schemas]

    hit = tools.execute("search_knowledge", json.dumps({"query": "do you take UPI"}))
    assert hit["found"] is True
    assert hit["passages"][0]["source"].startswith("fees-and-payments.md")
    assert events[-1]["type"] == "knowledge_search" and events[-1]["grounded"] is True

    miss = tools.execute("search_knowledge", json.dumps({"query": "zzzz qqqq"}))
    assert miss["found"] is False and "Do not guess" in miss["note"]

    bad = tools.execute("search_knowledge", json.dumps({"query": ""}))
    assert "error" in bad


def test_tool_hidden_when_knowledge_disabled(tools):
    assert "search_knowledge" not in [s["function"]["name"] for s in tools.schemas]
    assert "error" in tools.execute("search_knowledge", '{"query": "x"}')


def test_retrieval_eval_runs_on_golden_set():
    report = evaluate(make_retriever(), GOLDEN, k=3)
    assert report.answerable == 20 and report.out_of_scope == 3
    # Lexical baseline only; the neural embedder is measured with the CLI.
    assert report.hit_at_k >= 0.5
    assert 0 < report.mrr <= 1
