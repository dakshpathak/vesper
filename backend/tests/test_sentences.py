import pytest

from app.speech.sentences import SentenceChunker, split_sentences


def feed_all(chunker, deltas):
    out = []
    for d in deltas:
        out += chunker.feed(d)
    return out + chunker.flush()


def test_splits_sentences_as_tokens_arrive():
    c = SentenceChunker()
    first = c.feed("Yes, Dr. Mehta is available tomorrow. ")
    assert first == ["Yes, Dr. Mehta is available tomorrow."]
    assert feed_all(c, ["Which ", "time ", "suits you?"]) == ["Which time suits you?"]


def test_does_not_split_on_doctor_abbreviation():
    c = SentenceChunker()
    out = feed_all(c, ["Your appointment is with Dr. ", "Mehta at ten. ", "Thank you!"])
    assert out == ["Your appointment is with Dr. Mehta at ten.", "Thank you!"]


def test_long_text_without_punctuation_is_cut_at_a_space():
    c = SentenceChunker(max_chars=40)
    out = c.feed("word " * 20)
    assert out and all(len(s) <= 41 for s in out)


@pytest.mark.parametrize("size", [1, 4, 1000])  # characters per streamed delta
@pytest.mark.parametrize("sentences", [
    ["A consultation with Dr. Mehta costs Rs. 500 at the desk.", "Shall I book it?"],
    ["Dr. Iyer is free at 10 a.m. on Monday or 4 p.m. on Tuesday.", "Which works best?"],
    ["The last slot today is at 4:30 p.m.", "Would you like it?"],
    ["I'm afraid the answer is no.", "Would another day work?"],
    ["Please wait outside room no. 5 on the first floor.", "The doctor will call you."],
])
def test_abbreviations_split_only_where_a_sentence_ends(sentences, size):
    text = " ".join(sentences)
    deltas = [text[i:i + size] for i in range(0, len(text), size)]
    assert feed_all(SentenceChunker(), deltas) == sentences


def test_waits_for_the_next_word_after_an_ambiguous_abbreviation():
    c = SentenceChunker()
    assert c.feed("The last slot is at 4 p.m. ") == []
    assert c.feed("Would") == ["The last slot is at 4 p.m."]
    assert c.flush() == ["Would"]


def test_long_text_is_never_cut_inside_an_amount():
    text = "the full package with every test included is 12,500 rupees in total"
    for max_chars in range(20, len(text)):
        out = feed_all(SentenceChunker(max_chars=max_chars), [text])
        assert " ".join(out) == text


def test_split_sentences_matches_the_streaming_rules_on_complete_text():
    text = "Dr. Mehta is in at 10 a.m. on Monday. We close at 5 p.m. Shall I book? Sadly, no."
    assert split_sentences(text) == [
        "Dr. Mehta is in at 10 a.m. on Monday.", "We close at 5 p.m.", "Shall I book?",
        "Sadly, no.",
    ]
    assert split_sentences("") == []
