import pytest

from cohost.addressing import (
    EchoGuard,
    Mode,
    NameDetector,
    TurnGate,
    Verdict,
    normalize,
)

ALIASES = ["Emcee", "MC", "Em C", "Emsee", "co-host"]


@pytest.fixture
def detector() -> NameDetector:
    return NameDetector(ALIASES, fuzzy_names=["Emcee"])


def test_normalize_strips_punctuation_and_possessive():
    assert normalize("M.C.'s take?") == "m c take"
    assert normalize("Isn’t it, EMCEE!") == "isnt it emcee"
    assert normalize("Café — co-host") == "cafe co host"


@pytest.mark.parametrize(
    "text",
    [
        "The performance was phenomenal, don't you think Emcee?",
        "Emcee, what did you think of that?",
        "wasn't that amazing, MC",
        "What do you say, M.C.?",
        "what do you say m c",
        "Right, Em C?",
        "my co-host agrees, right?",
        "Hey cohost!",
        "Emcee's favourite act tonight?",
        "Emcey, you there?",  # STT near-miss
        "emsee what do you think",
        "AMCEE tell them",  # one-letter slip
    ],
)
def test_detects_name(detector, text):
    assert detector.find(text) is not None, text


@pytest.mark.parametrize(
    "text",
    [
        "Ladies and gentlemen, please welcome our next performers!",
        "Give it up for the dance crew",
        "I am so excited to be here tonight",
        "Is it a match? Some comic relief now",  # 'mc' must not match inside words
        "The employees did a great job",
        "Mice and cats",
        "We'll be back after a short break",
    ],
)
def test_ignores_unrelated(detector, text):
    assert detector.find(text) is None, text


@pytest.mark.parametrize(
    "text",
    ["Emcee", "Emcee?", "Hey Emcee,", "M.C.!", "Okay, Emcee", "Emcee, quick question", "Emcey..."],
)
def test_name_only(detector, text):
    assert detector.is_name_only(text), text


@pytest.mark.parametrize(
    "text",
    [
        "Emcee, remind everyone who opened the show tonight?",
        "That was phenomenal, don't you think, Emcee?",
        "Welcome everyone",  # no name at all
        "Emcee what do you think",
    ],
)
def test_not_name_only(detector, text):
    assert not detector.is_name_only(text), text


def test_echo_guard_flags_bleed():
    g = EchoGuard()
    g.add_agent_text("Absolutely, that performance was electric and the crowd loved every second!", now=100.0)
    bleed = "that performance was electric and the crowd loved every"
    assert g.is_echo(bleed, overlapped_agent_speech=True, now=101.0)
    assert g.is_echo(bleed, overlapped_agent_speech=False, now=101.0)


def test_echo_guard_ignores_real_host_turn():
    g = EchoGuard()
    g.add_agent_text("Absolutely, that performance was electric!", now=100.0)
    host = "Ha, you're right. Now let's welcome our next act to the stage"
    assert not g.is_echo(host, overlapped_agent_speech=True, now=102.0)


def test_echo_guard_window_expires():
    g = EchoGuard(window_s=10)
    g.add_agent_text("What a night it has been at Shine-on", now=0.0)
    assert g.is_echo("what a night it has been", overlapped_agent_speech=False, now=5.0)
    assert not g.is_echo("what a night it has been", overlapped_agent_speech=False, now=30.0)


def test_echo_guard_short_fragments_only_when_overlapping_and_exact():
    g = EchoGuard()
    g.add_agent_text("Absolutely!", now=0.0)
    assert g.is_echo("absolutely", overlapped_agent_speech=True, now=0.5)
    assert not g.is_echo("absolutely", overlapped_agent_speech=False, now=0.5)


def _gate(**kw) -> TurnGate:
    return TurnGate(NameDetector(ALIASES, ["Emcee"]), EchoGuard(), **kw)


def test_gate_named_replies():
    d = _gate().decide(
        "That was phenomenal, don't you think Emcee?",
        mode=Mode.ADDRESSED,
        seconds_since_agent_spoke=None,
        overlapped_agent_speech=False,
    )
    assert d.verdict is Verdict.REPLY and d.name_match is not None


def test_gate_unaddressed_listens():
    d = _gate().decide(
        "Please put your hands together for the band",
        mode=Mode.ADDRESSED,
        seconds_since_agent_spoke=None,
        overlapped_agent_speech=False,
    )
    assert d.verdict is Verdict.LISTEN


def test_gate_followup_asks_classifier_inside_window_only():
    gate = _gate(followup_window_s=10)
    inside = gate.decide("What did you think of the costumes?", mode=Mode.ADDRESSED,
                         seconds_since_agent_spoke=4.0, overlapped_agent_speech=False)
    outside = gate.decide("What did you think of the costumes?", mode=Mode.ADDRESSED,
                          seconds_since_agent_spoke=40.0, overlapped_agent_speech=False)
    assert inside.verdict is Verdict.ASK_CLASSIFIER
    assert outside.verdict is Verdict.LISTEN


def test_gate_followup_disabled():
    gate = _gate(followup_classifier=False)
    d = gate.decide("What did you think?", mode=Mode.ADDRESSED,
                    seconds_since_agent_spoke=2.0, overlapped_agent_speech=False)
    assert d.verdict is Verdict.LISTEN


def test_gate_modes():
    gate = _gate()
    kw = dict(seconds_since_agent_spoke=None, overlapped_agent_speech=False)
    assert gate.decide("hello everyone", mode=Mode.ALWAYS, **kw).verdict is Verdict.REPLY
    assert gate.decide("Emcee, say hi", mode=Mode.MANUAL, **kw).verdict is Verdict.LISTEN


def test_gate_echo_beats_everything():
    gate = _gate()
    gate.echo.add_agent_text("I'm Emcee, your co-host, and this crowd is on fire tonight", now=10.0)
    d = gate.decide("I'm Emcee your co-host and this crowd is on fire", mode=Mode.ALWAYS,
                    seconds_since_agent_spoke=0.5, overlapped_agent_speech=True, now=11.0)
    assert d.verdict is Verdict.ECHO


@pytest.mark.parametrize(
    "emcee_said, host_said",
    [
        ("Wow, what a performance! Do you think anyone can top that tonight?", "Emcee, what do you think?"),
        ("What a night it has been so far!", "What a night, Emcee!"),
        ("Are you ready to rock?", "Emcee, are you ready?"),
        ("Thank you so much, everyone!", "Thank you so much, Emcee."),
        ("Who's ready for the next act?", "Emcee, who's the next act?"),
    ],
)
def test_named_line_reusing_emcee_words_is_not_echo(emcee_said, host_said):
    gate = _gate()
    gate.echo.add_agent_text(emcee_said, now=100.0)
    # well after Emcee stopped: bleed is impossible
    d = gate.decide(host_said, mode=Mode.ADDRESSED, seconds_since_agent_spoke=10.0,
                    overlapped_agent_speech=False, now=110.0)
    assert d.verdict is Verdict.REPLY, (host_said, d)
    # even inside the bleed window: the host said the name, Emcee did not
    d = gate.decide(host_said, mode=Mode.ADDRESSED, seconds_since_agent_spoke=0.5,
                    overlapped_agent_speech=True, now=101.0)
    assert d.verdict is Verdict.REPLY, (host_said, d)


@pytest.mark.parametrize(
    "text",
    [
        "Good evening everyone, I'm Vishwas and I'll be your MC tonight!",
        "As your emcee tonight, I promise a wonderful show",
        "Big round of applause for both your emcees!",
        "The M.C. will be right back",
    ],
)
def test_host_calling_themself_the_mc_is_ambiguous(text):
    det = NameDetector(ALIASES, ["Emcee"])
    m = det.find(text)
    assert m is not None and m.ambiguous, (text, m)
    assert not det.is_name_only(text)
    d = _gate().decide(text, mode=Mode.ADDRESSED, seconds_since_agent_spoke=None, overlapped_agent_speech=False)
    assert d.verdict is Verdict.ASK_CLASSIFIER
    d = _gate(followup_classifier=False).decide(
        text, mode=Mode.ADDRESSED, seconds_since_agent_spoke=None, overlapped_agent_speech=False
    )
    assert d.verdict is Verdict.LISTEN


@pytest.mark.parametrize(
    "text",
    [
        "I'm Vishwas, your host and MC for tonight",
        "Hi, I am tonight's MC",
        "I'm Vishwas, MC for the evening",
        "Hello, I am MC Vishwas",
        "Your host and emcee for tonight, Vishwas!",
        "Emcee and I will be right back after the break",
    ],
)
def test_talking_about_the_mc_is_ambiguous(text):
    m = NameDetector(ALIASES, ["Emcee"]).find(text)
    assert m is not None and m.ambiguous, (text, m)


@pytest.mark.parametrize(
    "text",
    [
        "Emcee, what do you think?",
        "Emcee what do you think",
        "Emcee remind everyone who opened the show tonight.",
        "MC you there?",
        "What a night. Emcee.",
        "Hey Emcee!",
        "Thanks, Emcee!",
        "Wasn't that amazing, MC",
        "That performance was phenomenal, don't you think Emcee?",
        "So, Emcee, any thoughts?",
        "And Emcee, how was that?",
        "my co-host agrees, right?",
    ],
)
def test_calling_position_is_a_direct_address(text):
    m = NameDetector(ALIASES, ["Emcee"]).find(text)
    assert m is not None and not m.ambiguous, (text, m)


def test_later_direct_address_wins_over_ambiguous_mention():
    m = NameDetector(ALIASES, ["Emcee"]).find("I'll be your MC tonight, and Emcee, you'll help me, right?")
    assert m is not None and not m.ambiguous


def test_mode_parse():
    assert Mode.parse(" Always ") is Mode.ALWAYS
    with pytest.raises(ValueError):
        Mode.parse("loud")
