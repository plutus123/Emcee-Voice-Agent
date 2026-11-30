"""Keep Emcee's lines short. On stage a co-host gets one or two sentences, then hands back.

Two layers, both applied in EmceeAgent.llm_node:
  * a reminder appended to every reply's (private) chat context: recency beats a long system prompt;
  * a hard stop at a sentence boundary once the reply reaches the sentence or word budget,
    so a rambling generation is cut cleanly instead of mid-word by max_tokens.
"""

from __future__ import annotations

REMINDER = (
    "Reply now as {name}, out loud on stage: one or two short spoken sentences (under 30 words); up to "
    "three only if the host or an [Operator cue] asked for an introduction, a recap or an announcement. "
    "Say the key part first (the name, the applause call, the sign-off), then stop. No lists, no stage "
    "directions. Only mention what you were told: never describe moments of a performance you did not hear about."
)

_ENDERS = ".!?"
_CLOSERS = "\"')]}”’"
# "Dr. Mehta", "Mrs. Kapoor", "St. Xavier's", "A. R. Rahman": a full stop that is not a sentence end.
_ABBREVIATIONS = frozenset("mr mrs ms mx dr st jr sr prof mt vs ft".split())


# "Wow!", "Absolutely!", "With pleasure!": an interjection is not one of the sentences a reply may
# use up, or "Wow! Just wow! <the actual praise>" would be cut before the performer's name.
INTERJECTION_MAX_WORDS = 2


class SentenceCap:
    """Streaming filter: feed text chunks, get back what may still be spoken.

    A sentence ends at '.', '!' or '?' (optionally followed by quotes/brackets) followed by
    whitespace or the end of the stream; an ellipsis ("Oh... wow") is a pause, not an end.
    After ``max_sentences`` sentences (interjections of up to INTERJECTION_MAX_WORDS words don't
    count), or after the first sentence that ends past ``max_words`` words, everything else is
    dropped.
    """

    def __init__(self, max_sentences: int = 3, max_words: int = 55) -> None:
        self.max_sentences = max_sentences
        self.max_words = max_words
        self.sentences = 0
        self.words = 0
        self.done = False
        self._pending_end = False  # saw an ender; waiting to see whitespace
        self._in_word = False
        self._word = ""  # the word being written, to recognise "Dr." and initials
        self._words_at_last_end = 0

    def _is_abbreviation(self) -> bool:
        core = self._word.rstrip(_ENDERS + _CLOSERS).lstrip("\"'([{“‘").lower()
        return core in _ABBREVIATIONS or (len(core) == 1 and core.isalpha())

    def _is_ellipsis(self) -> bool:
        return self._word.rstrip(_CLOSERS).endswith("..")

    def feed(self, text: str) -> str:
        if self.done:
            return ""
        out: list[str] = []
        for ch in text:
            if self._pending_end:
                if ch in _CLOSERS or ch in _ENDERS:
                    out.append(ch)
                    self._word += ch
                    if ch == "." and self._is_ellipsis():
                        self._pending_end = False  # "Oh..." — a pause, not a full stop
                    continue
                if ch.isspace():
                    self._pending_end = False
                    if self.words - self._words_at_last_end > INTERJECTION_MAX_WORDS:
                        self.sentences += 1
                    self._words_at_last_end = self.words
                    if self.sentences >= self.max_sentences or self.words >= self.max_words:
                        self.done = True
                        return "".join(out)
                else:
                    self._pending_end = False  # "3.5", "e.g" — not a sentence end
            if ch.isspace():
                self._in_word = False
                self._word = ""
            else:
                if not self._in_word:
                    self._in_word = True
                    self.words += 1
                self._word += ch
            out.append(ch)
            if ch in _ENDERS and not (ch == "." and (self._is_abbreviation() or self._is_ellipsis())):
                self._pending_end = True
        return "".join(out)
