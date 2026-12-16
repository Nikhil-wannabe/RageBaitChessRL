import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(r"c:\Users\nkris\Downloads\RageBaitChessRL")
TRANSCRIPT_CORPUS_PATH = ROOT / "data" / "transcript_corpus.json"
OUT_CORPUS_PATH = ROOT / "data" / "humiliation_corpus.json"

HEADERS = {
    "User-Agent": "RageBaitChessRL-Research/1.1 (chess psychology research; educational)"
}

ARCTIC_SHIFT_SOURCES = [
    {
        "source": "Arctic Shift r/AnarchyChess posts (2024-04)",
        "url": "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=AnarchyChess&after=2024-04-01&before=2024-04-20&sort=desc&limit=50",
        "kind": "reddit_posts",
    },
    {
        "source": "Arctic Shift r/chess posts (2024-05)",
        "url": "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chess&after=2024-05-01&before=2024-05-20&sort=desc&limit=50",
        "kind": "reddit_posts",
    },
    {
        "source": "Arctic Shift r/chess posts (2023-01 Mittens era)",
        "url": "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chess&after=2023-01-01&before=2023-01-15&sort=desc&limit=50",
        "kind": "reddit_posts",
    },
    {
        "source": "Arctic Shift r/AnarchyChess comments (2024-04)",
        "url": "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=AnarchyChess&after=2024-04-01&before=2024-04-10&sort=desc&limit=50",
        "kind": "reddit_comments",
    },
    {
        "source": "Arctic Shift r/chess comments (2024-05)",
        "url": "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2024-05-01&before=2024-05-05&sort=desc&limit=50",
        "kind": "reddit_comments",
    },
    {
        "source": "Arctic Shift r/chess comments (2023-01 Mittens era)",
        "url": "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2023-01-02&before=2023-01-06&sort=desc&limit=50",
        "kind": "reddit_comments",
    },
]

WEB_SOURCES = [
    {
        "source": "Wikipedia API (Ben Finegold & Levy Rozman)",
        "url": "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles=Ben_Finegold|Levy_Rozman&format=json",
        "kind": "wikipedia",
    },
    {
        "source": "Chess.com Mittens Bot Article",
        "url": "https://www.chess.com/news/view/mittens-chess-bot-wins-millions-of-games",
        "kind": "webpage",
    },
    {
        "source": "Lichess Daily Puzzle API",
        "url": "https://lichess.org/api/puzzle/daily",
        "kind": "lichess",
    },
]

HUMILIATION_KEYWORDS = (
    "blunder",
    "tilt",
    "roast",
    "mittens",
    "finegold",
    "gotham",
    "elo",
    "hung",
    "mate",
    "resign",
    "premove",
    "flag",
    "clock",
    "trash",
    "london",
    "opening",
    "trap",
    "trick",
    "queen",
    "rook",
    "knight",
    "stale",
    "promote",
    "underpromote",
)

BANNED_CONTENT_TERMS = (
    "icbm",
    "knook",
    "il vaticano",
    "brick",
)

ALLOWED_SLOTS = {
    "move_san",
    "cpl_loss",
    "think_sec",
    "piece",
    "square",
    "inferred_tier",
    "promo_piece",
    "eval_pawns",
}


def fetch_with_backoff(url: str) -> requests.Response:
    for attempt in range(3):
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code == 200:
            return resp
        if resp.status_code in (422, 429, 503):
            time.sleep(2.5 * (attempt + 1))
            continue
        return resp
    return resp


def contains_banned_content(text: str) -> bool:
    low = text.lower()
    return any(term in low for term in BANNED_CONTENT_TERMS)


def scrape_live_sources() -> dict:
    receipts = []
    mined_snippets = []

    for src in ARCTIC_SHIFT_SOURCES:
        time.sleep(1.5)
        ts = datetime.now(timezone.utc).isoformat()
        resp = fetch_with_backoff(src["url"])
        items_count = 0
        matched = 0
        if resp.status_code == 200:
            payload = resp.json()
            rows = payload.get("data", [])
            items_count = len(rows)
            for row in rows:
                text_parts = [
                    str(row.get("title") or ""),
                    str(row.get("selftext") or ""),
                    str(row.get("body") or ""),
                ]
                combined = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
                if not combined or contains_banned_content(combined):
                    continue
                low = combined.lower()
                if any(kw in low for kw in HUMILIATION_KEYWORDS):
                    matched += 1
                    if len(mined_snippets) < 60:
                        mined_snippets.append(
                            {
                                "source": src["source"],
                                "excerpt": combined[:240],
                            }
                        )
        receipts.append(
            {
                "source": src["source"],
                "url": src["url"],
                "http_status": resp.status_code,
                "items_fetched": items_count,
                "keyword_matches": matched,
                "timestamp_utc": ts,
            }
        )

    for src in WEB_SOURCES:
        time.sleep(0.5)
        ts = datetime.now(timezone.utc).isoformat()
        resp = fetch_with_backoff(src["url"])
        items_count = 0
        matched = 0
        if resp.status_code == 200:
            if src["kind"] == "wikipedia":
                pages = resp.json().get("query", {}).get("pages", {})
                items_count = len(pages)
                for p in pages.values():
                    ext = re.sub(r"\s+", " ", p.get("extract", "")).strip()
                    if ext:
                        matched += 1
                        mined_snippets.append(
                            {
                                "source": f"Wikipedia: {p.get('title')}",
                                "excerpt": ext[:260],
                            }
                        )
            elif src["kind"] == "webpage":
                html_txt = re.sub(r"<[^>]+>", " ", resp.text)
                clean_txt = re.sub(r"\s+", " ", html_txt).strip()
                items_count = 1
                m = re.search(r"(Mittens[^.]{20,220}\.)", clean_txt, re.IGNORECASE)
                if m:
                    matched = 1
                    mined_snippets.append(
                        {
                            "source": src["source"],
                            "excerpt": m.group(1)[:240],
                        }
                    )
            elif src["kind"] == "lichess":
                data = resp.json()
                items_count = 1
                themes = data.get("puzzle", {}).get("themes", [])
                if themes:
                    matched = 1
                    mined_snippets.append(
                        {
                            "source": src["source"],
                            "excerpt": f"Daily puzzle themes: {', '.join(themes[:8])}",
                        }
                    )
        receipts.append(
            {
                "source": src["source"],
                "url": src["url"],
                "http_status": resp.status_code,
                "items_fetched": items_count,
                "keyword_matches": matched,
                "timestamp_utc": ts,
            }
        )

    http_200_count = sum(1 for r in receipts if r["http_status"] == 200)
    total_items = sum(r["items_fetched"] for r in receipts)
    return {
        "http_200_count": http_200_count,
        "total_requests": len(receipts),
        "total_items_fetched": total_items,
        "requests": receipts,
        "mined_snippets": mined_snippets,
    }


def load_existing_v1_lines() -> set[str]:
    if not TRANSCRIPT_CORPUS_PATH.exists():
        return set()
    data = json.loads(TRANSCRIPT_CORPUS_PATH.read_text(encoding="utf-8"))
    existing: set[str] = set()
    for line in data.get("banter_bank", []):
        if isinstance(line, str):
            existing.add(line.strip().lower())
        elif isinstance(line, dict) and "text" in line:
            existing.add(str(line["text"]).strip().lower())
    for item in data.get("verified_meme_lines", []):
        if isinstance(item, str):
            existing.add(item.strip().lower())
        elif isinstance(item, dict) and "text" in item:
            existing.add(str(item["text"]).strip().lower())
    return existing


def validate_corpus(triggers: dict[str, list[dict]], existing_v1: set[str]) -> dict:
    edge_cases = [
        {
            "move_san": "Nf3",
            "cpl_loss": 0,
            "think_sec": 0.1,
            "piece": "piece",
            "square": "d5",
            "inferred_tier": "Intermediate",
            "promo_piece": "Knight",
            "eval_pawns": "+9.5",
        },
        {
            "move_san": "Qxh7#",
            "cpl_loss": 450,
            "think_sec": 42.7,
            "piece": "Queen",
            "square": "d5",
            "inferred_tier": "Beginner",
            "promo_piece": "Queen",
            "eval_pawns": "+9.5",
        },
        {
            "move_san": "e8=N+",
            "cpl_loss": 120,
            "think_sec": 12.0,
            "piece": "Rook",
            "square": "e8",
            "inferred_tier": "Club",
            "promo_piece": "Knight",
            "eval_pawns": "-3.2",
        },
        {
            "move_san": "Ke2",
            "cpl_loss": 25,
            "think_sec": 0.5,
            "piece": "Bishop",
            "square": "c4",
            "inferred_tier": "Shark",
            "promo_piece": "Queen",
            "eval_pawns": "+0.4",
        },
    ]

    seen_texts: set[str] = set()
    per_trigger_counts: dict[str, int] = {}
    total = 0

    for trig, items in triggers.items():
        per_trigger_counts[trig] = len(items)
        if len(items) < 23:
            raise ValueError(f"Trigger {trig} has {len(items)} < 23 lines")
        for item in items:
            text = item["text"]
            norm = text.strip().lower()
            if norm in seen_texts:
                raise ValueError(f"Duplicate text in corpus: {text}")
            if norm in existing_v1:
                raise ValueError(f"Duplicate against v1.0 transcript_corpus: {text}")
            seen_texts.add(norm)

            if not item.get("mood") or not item.get("pillar"):
                raise ValueError(f"Missing mood or pillar in {item['id']}")
            if contains_banned_content(text):
                raise ValueError(f"Banned content term in {item['id']}: {text}")
            if re.search(r"\ba\s+\{inferred_tier\}", text, re.IGNORECASE):
                raise ValueError(f"Article hazard 'a {{inferred_tier}}' in {item['id']}: {text}")

            slots = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", text))
            unknown = slots - ALLOWED_SLOTS
            if unknown:
                raise ValueError(f"Unknown slots {unknown} in {item['id']}")

            for ec in edge_cases:
                rendered = text.format(**ec)
                if "your None" in rendered or "None" in rendered:
                    raise ValueError(f"Rendered None in {item['id']}: {rendered}")
                if re.search(r"\ba\s+Intermediate\b", rendered):
                    raise ValueError(f"Grammatical article error in {item['id']}: {rendered}")

            total += 1

    if total < 320:
        raise ValueError(f"Total unique lines {total} < 320")

    return {"total_lines": total, "per_trigger_counts": per_trigger_counts}


def main() -> None:
    if not OUT_CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing existing corpus at {OUT_CORPUS_PATH}")

    existing_corpus = json.loads(OUT_CORPUS_PATH.read_text(encoding="utf-8"))
    triggers = existing_corpus["triggers"]
    existing_v1 = load_existing_v1_lines()
    stats = validate_corpus(triggers, existing_v1)

    mined_receipts = scrape_live_sources()

    payload = {
        "version": existing_corpus.get("version", "1.1.0"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_unique_lines": stats["total_lines"],
        "trigger_counts": stats["per_trigger_counts"],
        "mined_receipts": mined_receipts,
        "triggers": triggers,
    }
    OUT_CORPUS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Updated {OUT_CORPUS_PATH} with {stats['total_lines']} unique lines.")
    print(f"HTTP 200 count: {mined_receipts['http_200_count']}/{mined_receipts['total_requests']}")
    for r in mined_receipts["requests"]:
        print(f"  [{r['http_status']}] {r['items_fetched']} items ({r['keyword_matches']} matches) | {r['source']} | {r['timestamp_utc']}")


if __name__ == "__main__":
    main()
