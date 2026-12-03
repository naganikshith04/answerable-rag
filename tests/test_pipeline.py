from answerable_rag.config import Settings
from answerable_rag.llm import ScriptedLLM
from answerable_rag.pipeline import Thresholds
from answerable_rag.verify import normalise, quote_in_chunk

from .conftest import make_rag

Q = "What causes the tides?"
QUOTE = "caused by the gravitational pull of the Moon"


def answer(chunk_id="tides#0", quote=QUOTE, text="Tides come from the Moon's pull."):
    return {"answerable": True, "answer_sentences": [{"text": text, "chunk_id": chunk_id, "quote": quote}]}


def rating(*flags):
    return {"ratings": [{"index": i, "supported": f, "score": 5 if f else 1} for i, f in enumerate(flags)]}


DECLINE = {"answerable": False, "answer_sentences": []}


def th(**kw):
    base = dict(t_retrieval=-1.0, t_support=0.5, max_retries=0, max_llm_calls=12)
    return Thresholds(**{**base, **kw})


def run(replies, **kw):
    r = make_rag(llm=ScriptedLLM(replies))
    return r, r.pipe.ask(Q, thresholds=th(**kw))


def test_a_good_answer():
    _, res = run([answer(), rating(True)])
    assert res.outcome == "answered" and not res.abstain and res.supported_fraction == 1.0
    assert res.citations[0].chunk_id == "tides#0" and res.citations[0].doc == "tides"
    steps = [t["step"] for t in res.trace]
    assert steps[:2] == ["retrieve", "gate"] and "validate" in steps and "verify" in steps
    assert res.trace[-1]["step"] == "answered" and res.llm_calls == 2


def test_b_fabricated_chunk_dropped_and_abstains():
    _, res = run([answer(chunk_id="ghost#9")])
    assert res.abstain and res.reason == "no_valid_citation" and res.citations == []
    _, res = run([{"answerable": True, "answer_sentences": [
        {"text": "bad", "chunk_id": "ghost#9", "quote": "x y z"},
        {"text": "good", "chunk_id": "tides#0", "quote": QUOTE}]}, rating(True)])
    assert [c.chunk_id for c in res.citations] == ["tides#0"] and res.answer == "good"
    assert any(t.get("dropped") for t in res.trace if t["step"] == "validate")


def test_c_quote_must_be_substring():
    _, res = run([answer(quote="the moon is made of green cheese")])
    assert res.reason == "no_valid_citation"
    assert quote_in_chunk("THE GRAVITATIONAL pull, of the moon!", "the gravitational pull of the Moon")
    assert not quote_in_chunk("grav", "the gravitational pull") and normalise("A,  B") == "a b"


def test_d_mixed_verdict_is_partial():
    two = {"answerable": True, "answer_sentences": [
        {"text": "Supported claim.", "chunk_id": "tides#0", "quote": QUOTE},
        {"text": "Unsupported claim.", "chunk_id": "tides#0", "quote": "Tides are caused"}]}
    _, res = run([two, rating(True, False)], t_support=1.0)
    assert res.outcome == "partial" and res.answer == "Supported claim."
    assert res.unsupported == ["Unsupported claim."] and res.supported_fraction == 0.5


def test_d2_one_of_five_supported_is_not_partial():
    five = {"answerable": True, "answer_sentences": [
        {"text": f"Claim {i}.", "chunk_id": "tides#0", "quote": QUOTE} for i in range(5)]}
    _, res = run([five, rating(True, False, False, False, False)], t_support=1.0)
    assert res.abstain and res.outcome == "abstain" and res.reason == "unsupported"
    assert res.answer is None and res.supported_fraction == 0.2


def test_e_failure_rewrite_success():
    r, res = run([DECLINE, {"query": "tides gravitational pull moon"}, answer(), rating(True)], max_retries=2)
    assert res.outcome == "answered" and res.retries == 1
    assert [t["step"] for t in res.trace].count("rewrite") == 1
    assert len(r.llm.calls) == 4


def test_f_retry_exhausted_after_exact_cap():
    replies = [DECLINE, {"query": "a"}, DECLINE, {"query": "b"}, DECLINE]
    r, res = run(replies, max_retries=2)
    assert res.abstain and res.reason == "retry_exhausted" and res.retries == 2
    assert len(r.llm.calls) == 5 and not r.llm.queue


def test_unsupported_reason_without_retries():
    _, res = run([answer(), rating(False)])
    assert res.abstain and res.reason == "unsupported" and res.supported_fraction == 0.0


def test_llm_call_cap_blocks_retry():
    r, res = run([DECLINE], max_retries=2, max_llm_calls=2)
    assert res.reason == "model_declined" and res.retries == 0 and len(r.llm.calls) == 1


def test_g_low_retrieval_skips_answer_llm():
    r, res = run([], t_retrieval=0.99)
    assert res.abstain and res.reason == "low_retrieval" and r.llm.calls == []
    assert res.trace[1] == {"step": "gate", "passed": False, "top_score": res.top_score, "t_retrieval": 0.99}


def test_all_thresholds_off_answers_everything():
    _, res = run([answer(), rating(False)], t_support=0.0, t_retrieval=-1.0)
    assert res.outcome == "answered" and res.citations


def test_empty_index_abstains_no_documents():
    r = make_rag(docs={}, llm=ScriptedLLM())
    res = r.pipe.ask(Q)
    assert res.abstain and res.reason == "no_documents" and r.llm.calls == []


def test_judge_model_is_passed_to_verifier():
    r = make_rag(llm=ScriptedLLM([answer(), rating(True)]), settings=Settings())
    r.pipe.judge_model = "judge:1b"
    r.pipe.ask(Q, thresholds=th())
    assert [c["model"] for c in r.llm.calls] == [None, "judge:1b"]


def test_bad_model_output_is_treated_as_decline():
    _, res = run([{"nonsense": True}])
    assert res.reason == "model_declined"
