from __future__ import annotations

from heng_seng_agent.domain.models import Asset, Exchange


ASSETS: tuple[Asset, ...] = (
    Asset(ticker="0700.HK", name="Tencent", exchange=Exchange.HKEX, exchange_calendar="XHKG", timezone="Asia/Hong_Kong", currency="HKD", provider_symbol="0700.HK", discussion_code="0700"),
    Asset(ticker="9988.HK", name="Alibaba", exchange=Exchange.HKEX, exchange_calendar="XHKG", timezone="Asia/Hong_Kong", currency="HKD", provider_symbol="9988.HK", discussion_code="9988"),
    Asset(ticker="0005.HK", name="HSBC", exchange=Exchange.HKEX, exchange_calendar="XHKG", timezone="Asia/Hong_Kong", currency="HKD", provider_symbol="0005.HK", discussion_code="0005"),
    Asset(ticker="3690.HK", name="Meituan", exchange=Exchange.HKEX, exchange_calendar="XHKG", timezone="Asia/Hong_Kong", currency="HKD", provider_symbol="3690.HK", discussion_code="3690"),
    Asset(ticker="1810.HK", name="Xiaomi", exchange=Exchange.HKEX, exchange_calendar="XHKG", timezone="Asia/Hong_Kong", currency="HKD", provider_symbol="1810.HK", discussion_code="1810"),
    Asset(ticker="005930.KS", name="Samsung Electronics", exchange=Exchange.KRX, exchange_calendar="XKRX", timezone="Asia/Seoul", currency="KRW", provider_symbol="005930.KS", discussion_code="005930"),
    Asset(ticker="000660.KS", name="SK Hynix", exchange=Exchange.KRX, exchange_calendar="XKRX", timezone="Asia/Seoul", currency="KRW", provider_symbol="000660.KS", discussion_code="000660"),
    Asset(ticker="035420.KS", name="NAVER", exchange=Exchange.KRX, exchange_calendar="XKRX", timezone="Asia/Seoul", currency="KRW", provider_symbol="035420.KS", discussion_code="035420"),
    Asset(ticker="035720.KS", name="Kakao", exchange=Exchange.KRX, exchange_calendar="XKRX", timezone="Asia/Seoul", currency="KRW", provider_symbol="035720.KS", discussion_code="035720"),
    Asset(ticker="005380.KS", name="Hyundai Motor", exchange=Exchange.KRX, exchange_calendar="XKRX", timezone="Asia/Seoul", currency="KRW", provider_symbol="005380.KS", discussion_code="005380"),
)


ASSET_BY_TICKER = {asset.ticker: asset for asset in ASSETS}


def get_asset(ticker: str) -> Asset:
    try:
        return ASSET_BY_TICKER[ticker]
    except KeyError as exc:
        raise KeyError(f"Unknown ticker: {ticker}") from exc
