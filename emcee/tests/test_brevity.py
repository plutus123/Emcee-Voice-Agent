from cohost.brevity import SentenceCap
from cohost.emcee import reply_cap


def run(chunks: list[str], **kw) -> str:
    cap = SentenceCap(**kw)
    return "".join(cap.feed(c) for c in chunks)


def test_passes_short_reply_through():
    assert run(["Absolutely", "! What a", " show."]) == "Absolutely! What a show."


def test_cuts_after_max_sentences():
    text = "Yes! That was truly electric. The whole crowd loved it. Let's hear it again! And once more."
    assert run([text], max_sentences=3) == "Yes! That was truly electric. The whole crowd loved it. Let's hear it again!"


def test_cut_works_across_chunk_boundaries():
    chunks = ["Absolutely", "!", " The Star", "light Movers were ", "amazing", ".", " Their moves were", " sharp", ". Extra", " stuff here."]
    assert run(chunks, max_sentences=2) == "Absolutely! The Starlight Movers were amazing. Their moves were sharp."


def test_decimal_and_abbreviation_do_not_end_sentences_early():
    assert run(["They scored 9.5 out of ten. Wow! That is a record. Even more to come."], max_sentences=2) == \
        "They scored 9.5 out of ten. Wow! That is a record."


def test_word_budget_stops_at_next_sentence_end():
    long = " ".join(["word"] * 60) + ". Second sentence here."
    out = run([long], max_sentences=5, max_words=55)
    assert out.endswith("word.") and "Second" not in out


def test_quotes_after_ender_are_kept():
    assert run(['He said "wow, amazing!" Then there was more. And more after that.'], max_sentences=2) == \
        'He said "wow, amazing!" Then there was more.'


def _stream(text: str, size: int = 4, **kw) -> str:
    cap = SentenceCap(**kw)
    return "".join(cap.feed(text[i:i + size]) for i in range(0, len(text), size))


def test_titles_and_initials_are_not_sentence_ends():
    assert _stream("Yes! Let's hear it for Mr. and Mrs. Kapoor, everyone!") == \
        "Yes! Let's hear it for Mr. and Mrs. Kapoor, everyone!"
    assert _stream("Wow! What a night! A huge thank you to our host, Dr. Mehta, and to all of you!") == \
        "Wow! What a night! A huge thank you to our host, Dr. Mehta, and to all of you!"
    assert _stream("Next up, A. R. Rahman's greatest hits from St. Xavier's choir! Get ready!") == \
        "Next up, A. R. Rahman's greatest hits from St. Xavier's choir! Get ready!"


def test_nothing_after_done():
    cap = SentenceCap(max_sentences=1)
    assert cap.feed("That was really something. ") == "That was really something."
    assert cap.feed("More words here.") == ""


# -- interjections and pauses don't use up the budget (review finding: names got cut) -------------
def test_interjections_do_not_count_as_sentences():
    banter = reply_cap(cue=False)
    text = ("With pleasure! Opening our show tonight is an incredible dance number that will get you moving. "
            "Please give a huge Shine-on welcome to Performer One!")
    out = "".join(banter.feed(text[i:i + 4]) for i in range(0, len(text), 4))
    assert out.endswith("Performer One!")


def test_ellipsis_is_a_pause():
    banter = reply_cap(cue=False)
    text = ("Oh... wow! That was something special. Let's hear it for Performer Two! "
            "What a performance that was. This fourth part must never be spoken.")
    out = "".join(banter.feed(text[i:i + 3]) for i in range(0, len(text), 3))
    assert out == "Oh... wow! That was something special. Let's hear it for Performer Two! What a performance that was."


def test_repeated_interjections_keep_the_payoff():
    banter = reply_cap(cue=False)
    text = "Wow! Just wow! Performer Three had this whole room in stitches."
    assert "".join(banter.feed(c) for c in text) == text


def test_banter_still_stops_a_ramble():
    banter = reply_cap(cue=False)
    text = ("That was a genuinely incredible performance from start to finish tonight. "
            "The energy in this room went through the roof when they hit the final chorus together. "
            "Everyone was on their feet clapping along with every single beat of the song. "
            "This fourth sentence must never be spoken on stage.")
    out = "".join(banter.feed(text[i:i + 5]) for i in range(0, len(text), 5))
    assert "fourth sentence" not in out and out.endswith("beat of the song.")
