# External Integration Feasibility

This assessment is based on public Actor Store schemas and official Apify API
documentation reviewed for Milestone 3. It does not verify a paid run, live
dataset output, account-specific access, or current account pricing.

## Apify

The implementation uses the Apify REST API through the existing `requests`
dependency. The token is read from `APIFY_API_TOKEN`, sent in an authorization
header, and must never be committed or logged.

No paid Actor run was made. Social CLI commands are disabled unless
`--allow-paid-runs` is supplied. The configured combined charge cap is divided
across the four actor runs and passed as `maxTotalChargeUsd`. Before the first
live run, an engineer must confirm current pricing, account access, actor terms
and permissions.

## LIHKG

Candidate Actor:

- ID: `claude_code_reviewer/lihkg-scraper-en`
- Public page: https://apify.com/claude_code_reviewer/lihkg-scraper-en
- Pricing: public page lists $2.00 per 1,000 threads, with additional mode-specific event rates.

Public input fields include `mode`, `keywords`, `catIds`, `threadIds`, `threadUrls`, `maxItems`, `maxReplies`, `dateFrom`, `order`, `aiLabels`, `aiTopic`, `onlyNew`, `stateKey`, and proxy configuration.

Relevant public output fields include `thread_id`, `reply_id`, `author`, `content`, `own_text`, `created_at`, `last_reply_at`, `like_count`, `dislike_count`, `thread_url`, and `scraped_at`.

Feasibility:

- Search and thread modes appear suitable for recent collection.
- The Actor uses public LIHKG endpoints and may be rate-limited or restricted.
- It is a community Actor, not an official LIHKG integration.
- Proxy use and billing must be confirmed in account-specific settings.
- Historical LIHKG data is not assured merely because a date filter exists.

Status: adapter implemented against the public schema; live output, terms and
billing remain unverified.

## Naver Finance stock discussion board

Candidate Actor:

- ID: `hgservices/naver-stock-discussion-scraper`
- Public page: https://apify.com/hgservices/naver-stock-discussion-scraper
- Pricing: public page lists $1.00 per 1,000 scraped posts.

Input fields publicly documented:

```json
{
  "stocks": ["005930", "000660", "035420"],
  "dateFrom": "YYYY-MM-DD",
  "maxResults": 500
}
```

The public example includes `type`, `stockCode`, `stockName`, `market`,
`postId`, `url`, `title`, `text`, `writtenAt`, `author`, `authorProfileId`,
`isHolderVerified`, `views`, `likes`, `dislikes`, `postType`, `scrapedAt`, and
notice fields. Notice rows are not posts; `source_error` and `invalid_input`
notices make the source run partial.

Feasibility:

- Supports Korean stock codes and KOSPI/KOSDAQ boards.
- Supports an oldest-date filter and a per-stock result cap.
- `dateFrom` is documented as Korea time.
- Notice rows must be distinguished from posts.
- Community-maintained; public historical depth is not guaranteed.

Status: adapter implemented against the public schema; live output, terms and
billing remain unverified.

## Telegram

Candidate Actors:

1. `lofomachines/telegram-keyword-search-scraper`
   - Public keyword search and public channel discovery.
   - Input: `mode`, `keywords`, `maxResultsPerKeyword`, `afterDate`, `beforeDate`, optional country/language.
   - Public output: `text`, `date`, `source_url`, `source_name`, `view_count`, `reactions`, `source_id`, `sender`, channel details.
   - Public page lists $2.50 per 1,000 results.

2. `automation-lab/telegram-scraper`
   - Public channels/messages/comments/profiles via `t.me/s/`.
   - Public output includes message timestamps, views, reactions, comments, links, and channel metadata.
   - Public page lists $0.70 per 1,000 messages, with plan discounts.

Feasibility:

- Public Telegram content may be collected without a Telegram login in either candidate.
- Private channels/groups are outside the documented public content coverage.
- Channel selection and keyword coverage must be explicit and reviewable.
- The keyword Actor's discovery behavior may include inferred channels rather than a curated financial channel universe.

Status: keyword-search adapter implemented for both exchanges against the public
schema. Channel scraping is not implemented. No live output, terms, or billing
were verified.

## Implemented social-ingestion behavior and limitations

The CLI invokes four independently reported Actor runs: LIHKG search, Naver stock
boards, and one Telegram keyword search per exchange. It sends company names,
provider tickers and company-plus-stock/share terms. Naver's `dateFrom` is
calculated in Asia/Seoul. LIHKG's relative `dateFrom` filters thread activity;
Telegram's `afterDate` is a date-only input. These filters are prefilters. The
adapter applies an exact UTC publication-time cutoff to returned rows and rejects
naive, malformed, or future timestamps.

Actor runs are polled and dataset items are fetched with offset/limit pagination.
429 responses and GET transport/server errors receive bounded retries. An actor
start request is not retried after an ambiguous connection or server failure,
because its first attempt may already have started a paid run. Every actor run
has a platform-enforced maximum charge; the aggregate CLI cap is shared between
the four runs.

The selected public schemas do not document author follower counts for Naver or
LIHKG. Telegram exposes channel details such as subscriber counts, which are not
misrepresented as an individual author's follower count. Raw actor rows are
preserved in SQLite, including metadata that is not mapped into common columns.
Missing source URLs or invalid publication timestamps are not turned into
fabricated posts.

Unit verification uses mocked actor datasets and HTTP responses only. It verifies
normalization, persistence, deduplication, pagination, retry/error policy, and
CLI gating; it does not verify a live paid actor run or real returned dataset.

## Exa

Official SDK: `exa-py`, configured with `EXA_API_KEY`.

Public API usage supports neural or keyword search, date filters, number of results, highlights, text, and published dates.

Feasibility:

- Suitable for recent financial-news discovery.
- Published date availability varies by provider and result.
- Search relevance scores, if returned, must be normalized and not interpreted as model confidence.
- Articles without reliable publication timestamps must be excluded from historical features.

Status: implemented behind credentials using the official `exa-py` SDK.
The adapter uses `search_and_contents`, Pydantic domain validation, canonical URL
de-duplication, UTC timestamps, bounded retries/backoff and caller-side timeouts.
No live account run is claimed; unit tests use mocked SDK responses.

## Market data

`yfinance` is a viable initial provider, but it is not an official exchange feed and its adjustment, timezone, and revision behavior must be checked.

The implementation may support another provider later. It must store:

- raw ticker and provider response
- provider, symbol, session date
- timezone
- close/adjusted close
- collection time
- provider revision status

Status: implemented. Live 5-day history requests returned observations for all ten
registered symbols in the development environment. This result is availability
only, not a complete historical or account-quality feed verification.

## Independent source behavior

Each source adapter has a common result contract:

- normalized records
- source status
- run timestamp
- credential/configuration state
- provider run ID
- partial-failure details

No source failure is converted to a successful empty market-features dataset. News/social zero volumes are only valid for periods with successful collection and genuine absence; source failures remain unavailable.

## Platform restrictions

Before live use, the operator must confirm:

- the target actor is permitted to collect the content
- the target website's terms and robots policy permit the collection
- LIHKG and Naver do not prohibit bypass or automated collection
- Telegram public content can be used for this purpose and author privacy is respected
- Exa terms permit retention and downstream use
- author identifiers are retained only where permitted and are not exposed unnecessarily

No live paid run or credential-dependent integration test is included in design approval.
