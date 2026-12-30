"""
Data-layer caches: price history, options chains, and the Ollama probe.
No network: the provider and requests are monkeypatched.
"""
import pandas as pd
import pytest


# ── Price cache ──────────────────────────────────────────────────────────────

class _FakeTicker:
    calls = 0

    def __init__(self, ticker):
        self.ticker = ticker

    def history(self, period="1y", interval="1d", **kwargs):
        _FakeTicker.calls += 1
        idx = pd.bdate_range("2026-01-05", periods=40)
        return pd.DataFrame({"Close": range(40), "Open": 1.0, "High": 1.0, "Low": 1.0,
                             "Volume": 1}, index=idx)


@pytest.fixture
def fake_yf(monkeypatch):
    import data.price_data as pdm
    _FakeTicker.calls = 0
    monkeypatch.setattr(pdm.yf, "Ticker", _FakeTicker)
    monkeypatch.setattr(pdm, "_cache", {})
    return pdm


def test_cached_price_history_is_a_copy(fake_yf):
    first = fake_yf.get_price_history("ZZ", period="3mo")
    first["junk"] = 1  # a caller adding a column, as calculate_iv_rank did

    second = fake_yf.get_price_history("ZZ", period="3mo")

    assert "junk" not in second.columns
    assert _FakeTicker.calls == 1  # still served from cache


class _GapTicker(_FakeTicker):
    """Yahoo's empty session row: the date is there, the prices are not."""

    def history(self, period="1y", interval="1d", **kwargs):
        df = super().history(period, interval).astype(float)
        df.loc[df.index[-1], ["Open", "High", "Low", "Close"]] = float("nan")
        return df


def test_rows_with_no_close_are_dropped(fake_yf, monkeypatch):
    monkeypatch.setattr(fake_yf.yf, "Ticker", _GapTicker)
    df = fake_yf.get_price_history("ZZ", period="3mo")
    assert len(df) == 39
    assert df["Close"].notna().all()
    assert df["Close"].iloc[-1] == 38  # the last real bar is the latest one


def test_all_empty_history_is_none(fake_yf, monkeypatch):
    class _AllEmpty(_FakeTicker):
        def history(self, period="1y", interval="1d", **kwargs):
            df = super().history(period, interval).astype(float)
            df["Close"] = float("nan")
            return df

    monkeypatch.setattr(fake_yf.yf, "Ticker", _AllEmpty)
    assert fake_yf.get_price_history("ZZ", period="3mo") is None


def test_ttl_is_honoured(fake_yf, monkeypatch):
    fake_yf.get_price_history("ZZ", period="3mo", ttl=60)
    t0 = fake_yf._cache["ZZ_3mo_1d"]["ts"]
    monkeypatch.setattr(fake_yf.time, "time", lambda: t0 + 61)

    fake_yf.get_price_history("ZZ", period="3mo", ttl=60)

    assert _FakeTicker.calls == 2


# ── Options chain cache ──────────────────────────────────────────────────────

class _Chain:
    calls = 0
    calls_ = pd.DataFrame({"strike": [100.0], "impliedVolatility": [0.2]})
    puts = pd.DataFrame({"strike": [100.0], "impliedVolatility": [0.2]})


class _OptTicker:
    chain_calls = 0
    options_listed = ("2026-12-18", "2027-01-15")

    def __init__(self, ticker):
        self.ticker = ticker

    @property
    def options(self):
        return _OptTicker.options_listed

    def option_chain(self, expiry):
        _OptTicker.chain_calls += 1
        c = _Chain()
        c.calls = _Chain.calls_
        return c


@pytest.fixture
def fake_options(monkeypatch):
    import data.options_data as od
    _OptTicker.chain_calls = 0
    _OptTicker.options_listed = ("2026-12-18", "2027-01-15")
    monkeypatch.setattr(od.yf, "Ticker", _OptTicker)
    monkeypatch.setattr(od, "_cache", {})
    monkeypatch.setattr(od, "get_price_history", lambda *a, **k: None)
    return od


def test_nearest_and_explicit_nearest_share_one_fetch(fake_options):
    a = fake_options.get_options_chain("ZZ")
    b = fake_options.get_options_chain("ZZ", expiry="2026-12-18")
    c = fake_options.get_options_chain("ZZ", expiry="not-a-date")

    assert a["selected_expiry"] == b["selected_expiry"] == c["selected_expiry"] == "2026-12-18"
    assert _OptTicker.chain_calls == 1


def test_no_options_answer_is_cached_briefly(fake_options, monkeypatch):
    lookups = {"n": 0}

    class _NoOptions(_OptTicker):
        @property
        def options(self):
            lookups["n"] += 1
            return ()

    monkeypatch.setattr(fake_options.yf, "Ticker", _NoOptions)
    first = fake_options.get_options_chain("ZZ")
    second = fake_options.get_options_chain("ZZ")

    assert "error" in first and "error" in second
    assert lookups["n"] == 1


# ── Ollama probe ─────────────────────────────────────────────────────────────

def test_ollama_probe_is_cached(monkeypatch):
    import ai.client as client

    probes = {"n": 0}

    def fake_get(*a, **k):
        probes["n"] += 1
        raise client.requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(client.requests, "get", fake_get)
    monkeypatch.setattr(client, "_ollama_probe", {})

    assert client._ollama_available() is False
    assert client._ollama_available() is False
    assert probes["n"] == 1


def test_ollama_probe_expires(monkeypatch):
    import ai.client as client

    probes = {"n": 0}

    class _Resp:
        status_code = 200

    def fake_get(*a, **k):
        probes["n"] += 1
        return _Resp()

    clock = {"t": 1000.0}
    monkeypatch.setattr(client.requests, "get", fake_get)
    monkeypatch.setattr(client, "_ollama_probe", {})
    monkeypatch.setattr(client.time, "monotonic", lambda: clock["t"])

    assert client._ollama_available() is True
    clock["t"] += client._OLLAMA_PROBE_TTL_S + 1
    assert client._ollama_available() is True
    assert probes["n"] == 2
