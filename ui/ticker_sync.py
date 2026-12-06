"""
One active ticker for the whole app.

Each Trading Desk section, Research, Strategy Lab, and Model Lab has its own
ticker box. Switching names used to mean retyping it in every one. app.py now
calls reconcile_active_ticker() before any page renders: it adopts an edit made
in any section box as the new active ticker, then writes the active ticker into
every box, so they all follow.

Streamlit-free: works on any MutableMapping, so st.session_state in the app and
a plain dict in tests.
"""
from typing import MutableMapping

GLOBAL_KEY = "global_ticker"
SEEDED_KEY = "_ticker_seeded"

# Widget keys of the per-section ticker boxes (ui/trading/*, pages/research.py).
SECTION_KEYS = (
    "dt_ticker",
    "opt_ticker",
    "news_ticker",
    "predictions_ticker_input",
    "intraday_pred_ticker_input",
    "research_ticker_input",
)

# Strategy Lab and Model Lab read their default from this key.
LOOKUP_KEY = "quick_lookup_ticker"


def normalize(ticker: object) -> str:
    return str(ticker or "").upper().strip()


def reconcile_active_ticker(state: MutableMapping, default: str = "SPY") -> str:
    """
    Settle on one active ticker and push it to every section box.

    Order of precedence on a rerun:
      1. A section box the user just edited (its value differs from what was
         last written into it). That edit becomes the active ticker.
      2. The sidebar's global box.
      3. `default`.

    A box whose widget state Streamlit discarded (its page was not rendered)
    is simply re-seeded.
    """
    seeded: dict = state.get(SEEDED_KEY) or {}
    active = normalize(state.get(GLOBAL_KEY)) or normalize(default)

    for key in SECTION_KEYS:
        current = normalize(state.get(key))
        if current and key in seeded and current != seeded[key]:
            active = current
            break

    state[GLOBAL_KEY] = active
    for key in SECTION_KEYS:
        state[key] = active
        seeded[key] = active
    state[SEEDED_KEY] = seeded
    state[LOOKUP_KEY] = active
    return active
