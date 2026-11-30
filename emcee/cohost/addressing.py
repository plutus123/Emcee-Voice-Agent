"""Who is the host talking to? -- pure logic, no LiveKit imports (unit-testable).

Three questions are answered for every finished host turn:

1. ``NameDetector``  -- did the host say Emcee's name (or a known mis-transcription of it)?
2. ``EchoGuard``     -- is this "host turn" really Emcee's own voice leaking back from the PA
                        into the stage mic (bleed)? If so it must never trigger a reply.
3. ``TurnGate``      -- given the mode chosen by the operator, the name check, the echo check and
                        how recently Emcee spoke, should Emcee reply, ask the follow-up
                        classifier, or just listen and remember?
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
from typing import Iterable

# --------------------------------------------------------------------------------------
# text normalisation
# --------------------------------------------------------------------------------------

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_NON_WORD = re.compile(r"[^a-z0-9'\s]+")
_POSSESSIVE = re.compile(r"'s\b")


def normalize(text: str) -> str:
    """Lower-case, strip accents/punctuation, drop possessives. "M.C.'s" -> "m c"."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().translate(_APOSTROPHES)
    text = _NON_WORD.sub(" ", text)
    text = _POSSESSIVE.sub("", text)
    text = text.replace("'", "")
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return normalize(text).split()


def marked(text: str) -> str:
    """Like normalize(), but clause boundaries survive as standalone ',' and '?' tokens, so the
    position of a name ("Emcee, ...", "..., Emcee?") can be judged."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().translate(_APOSTROPHES)
    text = re.sub(r"\b([a-z])\.\s?(?=[a-z]\b)", r"\1", text)  # "M.C." / "M. C." -> "mc."
    text = re.sub(r"[?!]+", " ? ", text)
    text = re.sub(r"[,;:.…]+", " , ", text)
    text = _POSSESSIVE.sub("", text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z0-9?,\s]+", " ", text)
    return " ".join(text.split())


def _levenshtein(a: str, b: str, limit: int = 2) -> int:
    """Small edit distance with early exit (we only care about distance <= limit)."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(val)
            best = min(best, val)
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


# --------------------------------------------------------------------------------------
# 1. name detection
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NameMatch:
    alias: str  # which configured alias matched (or "~<token>" for a fuzzy match)
    span: str  # the text that matched in the normalised transcript
    # "I'll be your MC tonight", "your host and MC", "MC Vishwas": the word may mean the human
    # host (who is the MC of the night too), so a classifier decides instead of replying outright.
    ambiguous: bool = False


# A name right after one of these is talked *about* ("your MC", "as the emcee"), not *to*.
_DETERMINERS = frozenset("your the a an as both our my their his her other another".split())
# A name in "calling" position: at the start of a clause ("Emcee, ...", "Hey Emcee", "And Emcee,")...
_CLAUSE_OPENERS = frozenset(
    "hey hi hello oh oi ok okay so well now yo alright right thanks thank dear and but then also um uh plus".split()
)
# ...followed by a pause, or by words that start a question / request to it ("Emcee what ...").
_ADDRESS_NEXT = frozenset(
    (
        "you your youre youll youve yours yourself what whats how hows who whos why where wheres when which "
        "do does did dont doesnt didnt can cant could couldnt would wouldnt will wont should shall are arent "
        "is isnt was wasnt were have havent has tell say give remind introduce welcome help please lets let any "
        "got ready there here thoughts quick i im we listen look want be come show share take keep make my our "
        "this that favourite favorite"
    ).split()
)
_BOUNDARIES = frozenset({",", "?"})


def _is_vocative(before: list[str], after: list[str]) -> bool:
    """Is a name at this position spoken *to* someone ("Emcee, ...", "..., don't you think Emcee?")
    rather than *about* someone ("your host and MC for tonight", "MC Vishwas")?"""
    prev = before[-1] if before else None
    nxt = after[0] if after else None
    if prev in _DETERMINERS:
        return False
    if nxt == "?":
        return True  # "..., Emcee?"  "Thanks, Emcee!"
    clause_start = prev is None or prev in _BOUNDARIES or prev in _CLAUSE_OPENERS
    return clause_start and (nxt is None or nxt in _BOUNDARIES or nxt in _ADDRESS_NEXT)


class NameDetector:
    """Detects the co-host's name in a transcript.

    * ``aliases`` are matched on word boundaries after normalisation. Short all-letter aliases
      such as "mc" also match when spelled out ("M. C.", "m c").
    * Multi-word aliases ("co host") also match when joined ("cohost") or hyphenated.
    * ``fuzzy_names`` (normally just the main name) additionally match single words within edit
      distance 1, so "Emcey", "Emsee" or "Amcee" from the speech-to-text still count.
    * "MC" / "emcee" is also the job title of the human host, so a name-family alias only counts
      as a direct address in calling position ("Emcee, ...", "Hey Emcee", "..., Emcee?"). Any
      other mention ("your MC", "your host and MC for tonight", "MC Vishwas", "emcees") is
      reported as ambiguous and left to the classifier. "co-host" always means Emcee.
    """

    def __init__(self, aliases: Iterable[str], fuzzy_names: Iterable[str] = ()) -> None:
        self._patterns: list[tuple[str, re.Pattern[str], bool]] = []
        seen: set[str] = set()
        for alias in aliases:
            norm = normalize(alias)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            tokens = norm.split()
            if len(tokens) == 1 and len(norm) <= 3 and norm.isalpha():
                body = r"\s*".join(re.escape(ch) for ch in norm)  # "mc" -> m\s*c
            else:
                body = r"\s*".join(re.escape(t) for t in tokens)  # "co host" -> co\s*host
            role_word = "host" in norm  # "co-host" only ever means Emcee
            self._patterns.append((alias, re.compile(rf"\b{body}\b"), role_word))
        self._fuzzy = [normalize(n) for n in fuzzy_names if len(normalize(n)) >= 5]

    def find(self, text: str) -> NameMatch | None:
        """The first direct (calling-position) mention, else the first ambiguous one, else None."""
        mk = marked(text)
        if not mk:
            return None
        maybe: NameMatch | None = None
        for alias, pattern, role_word in self._patterns:
            for m in pattern.finditer(mk):
                direct = role_word or _is_vocative(mk[: m.start()].split(), mk[m.end() :].split())
                if direct:
                    return NameMatch(alias=alias, span=m.group(0))
                maybe = maybe or NameMatch(alias=alias, span=m.group(0), ambiguous=True)
        tokens = mk.split()
        for i, token in enumerate(tokens):
            if token in _BOUNDARIES or not self._fuzzy_hit(token):
                continue
            plural = any(token == f"{name}s" for name in self._fuzzy)
            if not plural and _is_vocative(tokens[:i], tokens[i + 1 :]):
                return NameMatch(alias=f"~{self._fuzzy[0]}", span=token)
            maybe = maybe or NameMatch(alias=f"~{self._fuzzy[0]}", span=token, ambiguous=True)
        return maybe

    def _fuzzy_hit(self, token: str) -> bool:
        return any(
            4 <= len(token) <= len(name) + 2 and _levenshtein(token, name, 1) <= 1 for name in self._fuzzy
        )

    def is_name_only(self, text: str) -> bool:
        """True for "Emcee?", "Hey Emcee," or "M.C.!": the host called the name and (probably)
        paused before the actual question."""
        match = self.find(text)
        if match is None or match.ambiguous:
            return False
        rest = normalize(text)
        for _, pattern, _ in self._patterns:
            rest = pattern.sub(" ", rest)
        leftover = [w for w in rest.split() if w not in _FILLERS and not self._fuzzy_hit(w)]
        return not leftover


# Words that do not make a turn more than "just calling the name".
_FILLERS = frozenset(
    "hey hi hello oh oi so and ok okay yo um uh er well right now alright all my our dear friend buddy "
    "please quick question tell me listen".split()
)


# --------------------------------------------------------------------------------------
# 2. echo guard (Emcee hearing itself through the PA)
# --------------------------------------------------------------------------------------


class EchoGuard:
    """Remembers what Emcee said recently and flags host turns that are mostly a copy of it.

    PA bleed reaches the stage mic within a fraction of a second, so anything Emcee said in the
    last ``window_s`` seconds is a candidate. A host turn is treated as echo when at least
    ``threshold`` of its words appear, in order, in Emcee's recent speech. The threshold is
    lowered when the host turn overlapped Emcee's speech (that is exactly when bleed happens).
    """

    def __init__(
        self,
        window_s: float = 20.0,
        threshold: float = 0.75,
        overlap_threshold: float = 0.55,
        min_words: int = 3,
    ) -> None:
        self.window_s = window_s
        self.threshold = threshold
        self.overlap_threshold = overlap_threshold
        self.min_words = min_words
        self._recent: deque[tuple[float, list[str]]] = deque()

    def add_agent_text(self, text: str, now: float | None = None) -> None:
        w = words(text)
        if w:
            self._recent.append((time.monotonic() if now is None else now, w))
            self._prune(now)

    def clear(self) -> None:
        self._recent.clear()

    def _prune(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        while self._recent and now - self._recent[0][0] > self.window_s:
            self._recent.popleft()

    def score(self, text: str, now: float | None = None) -> float:
        """Fraction of the host turn's words found (in order) in Emcee's recent speech."""
        self._prune(now)
        host = words(text)
        if not host or not self._recent:
            return 0.0
        agent: list[str] = [w for _, ws in self._recent for w in ws]
        sm = SequenceMatcher(None, host, agent, autojunk=False)
        matched = sum(block.size for block in sm.get_matching_blocks())
        return matched / len(host)

    def said_recently(self, phrase: str, now: float | None = None) -> bool:
        """Did Emcee itself say every word of ``phrase`` in the window (e.g. its own name)?"""
        self._prune(now)
        recent = {w for _, ws in self._recent for w in ws}
        target = words(phrase)
        return bool(target) and all(w in recent for w in target)

    def is_echo(self, text: str, *, overlapped_agent_speech: bool, now: float | None = None) -> bool:
        host = words(text)
        if not host:
            return False
        score = self.score(text, now)
        if len(host) < self.min_words:
            # Very short fragments ("absolutely", "thank you") are only echo when they were heard
            # while Emcee itself was talking and are a perfect copy.
            return overlapped_agent_speech and score >= 0.99
        limit = self.overlap_threshold if overlapped_agent_speech else self.threshold
        return score >= limit


# --------------------------------------------------------------------------------------
# 3. turn gate
# --------------------------------------------------------------------------------------


class Mode(str, Enum):
    ADDRESSED = "addressed"  # reply when named, or to a follow-up right after Emcee spoke
    ALWAYS = "always"  # reply to every host turn (rehearsals, a dialogue segment)
    MANUAL = "manual"  # never reply on its own; operator presses "Respond now"

    @classmethod
    def parse(cls, value: str) -> "Mode":
        try:
            return cls(value.strip().lower())
        except ValueError as e:
            raise ValueError(f"unknown mode {value!r}; use one of {[m.value for m in cls]}") from e


class Verdict(str, Enum):
    REPLY = "reply"
    ASK_CLASSIFIER = "ask_classifier"  # possible follow-up; let the fast LLM check decide
    LISTEN = "listen"  # remember it, stay quiet
    ECHO = "echo"  # Emcee's own voice; drop it entirely


@dataclass(frozen=True)
class GateDecision:
    verdict: Verdict
    reason: str
    name_match: NameMatch | None = None
    echo_score: float = 0.0


class TurnGate:
    def __init__(
        self,
        detector: NameDetector,
        echo_guard: EchoGuard,
        *,
        followup_window_s: float = 12.0,
        followup_classifier: bool = True,
    ) -> None:
        self.detector = detector
        self.echo = echo_guard
        self.followup_window_s = followup_window_s
        self.followup_classifier = followup_classifier

    def decide(
        self,
        text: str,
        *,
        mode: Mode,
        seconds_since_agent_spoke: float | None,
        overlapped_agent_speech: bool,
        now: float | None = None,
    ) -> GateDecision:
        if not words(text):
            return GateDecision(Verdict.LISTEN, "empty transcript")

        match = self.detector.find(text)
        # Bleed can only be transcribed in the short tail right after Emcee stops (while it talks,
        # speech-to-text hears silence), so only lines that started then are echo candidates. A
        # name that Emcee did not just say itself proves the host is talking.
        score = 0.0
        if overlapped_agent_speech:
            score = self.echo.score(text, now)
            if self.echo.is_echo(text, overlapped_agent_speech=True, now=now) and (
                match is None or self.echo.said_recently(match.span, now)
            ):
                return GateDecision(Verdict.ECHO, f"matches Emcee's own words ({score:.0%})", echo_score=score)

        if mode is Mode.MANUAL:
            return GateDecision(Verdict.LISTEN, "manual mode", match, score)
        if mode is Mode.ALWAYS:
            return GateDecision(Verdict.REPLY, "always mode", match, score)

        if match is not None and not match.ambiguous:
            return GateDecision(Verdict.REPLY, f"named ({match.span!r})", match, score)
        if match is not None:
            if self.followup_classifier:
                return GateDecision(
                    Verdict.ASK_CLASSIFIER, f"mentions {match.span!r} (may mean the host)", match, score
                )
            return GateDecision(Verdict.LISTEN, f"mentions {match.span!r} (may mean the host)", match, score)

        recent = (
            seconds_since_agent_spoke is not None
            and seconds_since_agent_spoke <= self.followup_window_s
        )
        if recent and self.followup_classifier:
            return GateDecision(
                Verdict.ASK_CLASSIFIER,
                f"possible follow-up ({seconds_since_agent_spoke:.1f}s after Emcee)",
                None,
                score,
            )
        return GateDecision(Verdict.LISTEN, "not addressed", None, score)
