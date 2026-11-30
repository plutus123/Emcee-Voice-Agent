"""Fast yes/no check: is the host talking to Emcee right now?

Used for host lines where the name alone does not settle it:
  * an un-named line right after Emcee spoke (Emcee: "That was electric!" -> Host: "What was your
    favourite part?"), and
  * an ambiguous mention ("I'll be your MC tonight": the human host is the MC of the night too).

One tiny gpt-4o-mini call (1 output token) with a hard timeout. On any error or timeout Emcee
stays quiet, which is the safe default on a live stage.
"""

from __future__ import annotations

import asyncio
import logging

import openai

logger = logging.getLogger("emcee.classifier")

_SYSTEM = (
    "You watch a live stage show. A human host is on stage with an AI co-host named {name}. The human "
    "host is often the MC or emcee of the night and may call themself that (\"I'm your MC tonight\"); "
    "that alone is not talking to {name}. Decide whether the host's latest line is directed at {name} "
    "and expects {name} to respond right now. Reply with exactly one word: YES or NO."
)

_USER = """Recent show transcript (oldest first):
{context}

The host's latest line: "{host_line}"

Answer YES if the host is replying to {name}, asking {name} a question, inviting {name}'s opinion or reaction, or calling on {name} to speak.
Answer NO if the host is talking to the audience, the performers or someone else, introducing themself or the next act, acknowledging {name} and moving on, or just continuing the show."""


class FollowupClassifier:
    def __init__(
        self,
        *,
        cohost_name: str,
        model: str = "gpt-4o-mini",
        timeout_s: float = 2.0,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self._name = cohost_name
        self._model = model
        self._timeout = timeout_s
        self._client = client or openai.AsyncOpenAI(max_retries=0)

    async def is_addressed(self, *, host_line: str, context: list[str]) -> tuple[bool, str]:
        prompt = _USER.format(
            name=self._name,
            context="\n".join(context[-8:]) or "(start of show)",
            host_line=host_line.strip()[:600],
        )
        try:
            resp = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM.format(name=self._name)},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=1,
                    temperature=0,
                ),
                timeout=self._timeout,
            )
        except asyncio.TimeoutError:
            return False, "classifier timeout"
        except Exception as e:  # noqa: BLE001 - never let the classifier break the show
            logger.warning("addressed-classifier failed: %s", e)
            return False, f"classifier error: {type(e).__name__}"
        answer = (resp.choices[0].message.content or "").strip().upper()
        return answer.startswith("Y"), f"classifier said {answer or '?'}"

    async def aclose(self) -> None:
        await self._client.close()
