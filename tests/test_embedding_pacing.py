"""
tests/test_embedding_pacing.py

Embedding calls must respect the Gemini free-tier limits without losing work:
  - stay under the per-minute budget by pacing
  - on a per-minute 429, wait the delay Google asks for and retry the SAME batch
  - on a per-day 429, stop immediately (no retries, no waiting)
No network calls: the Gemini client and the clock are faked.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import data_loader  # noqa: E402

PER_MINUTE_429 = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for metric: "
    "generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 100, model: gemini-embedding-1.0, "
    "description: Embed content requests per minute limit exceeded on Free Tier.\\nPlease retry in 32.49s.', "
    "'quotaId': 'EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier', 'retryDelay': '32s'}}"
)
PER_DAY_429 = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded ... limit: 1000, "
    "description: Embed content requests per day limit exceeded on Free Tier.\\nPlease retry in 9h4m49s.', "
    "'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier', 'retryDelay': '32689s'}}"
)


class FakeClient:
    """Returns one vector per text; raises the queued errors first."""

    def __init__(self, errors=()):
        self.errors = list(errors)
        self.calls: list[int] = []
        self.models = SimpleNamespace(embed_content=self._embed)

    def _embed(self, model, contents, config):
        self.calls.append(len(contents))
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2]) for _ in contents])


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept: list[float] = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


@pytest.fixture(autouse=True)
def _reset_window(monkeypatch):
    data_loader._EMBED_WINDOW.clear()
    monkeypatch.setattr(data_loader, "EMBED_TEXTS_PER_MINUTE", 90)
    yield
    data_loader._EMBED_WINDOW.clear()


def test_per_minute_429_waits_and_retries_same_batch():
    client, clock = FakeClient([PER_MINUTE_429]), FakeClock()
    out = data_loader._embed_with_retries(client, ["a", "b", "c"], "RETRIEVAL_DOCUMENT", sleep=clock.sleep)
    assert len(out) == 3
    assert client.calls == [3, 3]          # the same batch, retried once
    assert clock.slept == [pytest.approx(34.49)]  # Google's delay + 2 s margin


def test_per_day_429_stops_immediately():
    client, clock = FakeClient([PER_DAY_429]), FakeClock()
    with pytest.raises(data_loader.DailyQuotaExceeded) as exc:
        data_loader._embed_with_retries(client, ["a"], "RETRIEVAL_DOCUMENT", sleep=clock.sleep)
    assert client.calls == [1]
    assert clock.slept == []
    assert "429" in str(exc.value)  # ingest_corpus.py recognises it and halts cleanly


def test_gives_up_after_repeated_per_minute_limits():
    client, clock = FakeClient([PER_MINUTE_429] * 10), FakeClock()
    with pytest.raises(RuntimeError):
        data_loader._embed_with_retries(client, ["a"], "RETRIEVAL_DOCUMENT", sleep=clock.sleep)
    assert len(client.calls) == data_loader._MAX_RATE_LIMIT_WAITS + 1


def test_pacing_keeps_each_minute_under_the_limit():
    clock = FakeClock()
    sent = []
    for n in [64, 64, 64, 26, 64]:
        data_loader._wait_for_budget(n, now=clock.now, sleep=clock.sleep)
        sent.append((clock.t, n))
    for t, _ in sent:  # every 60-second window holds at most 90 texts
        assert sum(n for ts, n in sent if t - 60 < ts <= t) <= 90


def test_embed_texts_paces_a_large_document(monkeypatch):
    """194 chunks (the label that failed) go through with waits instead of failing."""
    client, clock = FakeClient(), FakeClock()
    monkeypatch.setattr(data_loader, "get_genai_client", lambda: client)
    monkeypatch.setattr(data_loader.time, "monotonic", clock.now)
    monkeypatch.setattr(data_loader.time, "sleep", clock.sleep)
    out = data_loader.embed_texts([f"chunk {i}" for i in range(194)])
    assert len(out) == 194
    assert max(client.calls) <= 90
    assert clock.slept, "expected at least one pacing wait for 194 texts at 90/minute"
