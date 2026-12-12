from app.speech.sentences import SentenceChunker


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
