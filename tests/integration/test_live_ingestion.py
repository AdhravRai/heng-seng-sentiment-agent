import os
from datetime import date

import pytest


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("RUN_LIVE_INTEGRATION") or not os.getenv("EXA_API_KEY"),
    reason="Set RUN_LIVE_INTEGRATION=1 and configure EXA_API_KEY",
)
def test_live_exa_search_is_optional() -> None:
    from heng_seng_agent.ingestion.news import ExaNewsProvider

    provider = ExaNewsProvider(api_key=os.environ["EXA_API_KEY"])
    response = provider.search(
        type("Asset", (), {
            "ticker": "0700.HK",
            "name": "Tencent",
            "provider_symbol": "0700.HK",
        })(),
        date.today(),
        date.today(),
    )
    assert response is not None
