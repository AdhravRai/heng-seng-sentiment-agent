import pytest

from heng_seng_agent.config.assets import ASSET_BY_TICKER, ASSETS, get_asset
from heng_seng_agent.domain.models import Exchange


def test_asset_registry_contains_exactly_ten_assets() -> None:
    assert len(ASSETS) == 10
    assert len(ASSET_BY_TICKER) == 10


def test_asset_registry_covers_both_exchanges() -> None:
    hk_assets = [asset for asset in ASSETS if asset.exchange == Exchange.HKEX]
    kr_assets = [asset for asset in ASSETS if asset.exchange == Exchange.KRX]

    assert len(hk_assets) == 5
    assert len(kr_assets) == 5
    assert {asset.ticker for asset in hk_assets} == {
        "0700.HK", "9988.HK", "0005.HK", "3690.HK", "1810.HK"
    }
    assert {asset.ticker for asset in kr_assets} == {
        "005930.KS", "000660.KS", "035420.KS", "035720.KS", "005380.KS"
    }


def test_asset_lookup_returns_registered_asset() -> None:
    samsung = get_asset("005930.KS")
    assert samsung.name == "Samsung Electronics"
    assert samsung.exchange_calendar == "XKRX"
    assert samsung.timezone == "Asia/Seoul"


def test_asset_lookup_rejects_unknown_ticker() -> None:
    with pytest.raises(KeyError, match="Unknown ticker"):
        get_asset("UNKNOWN")
