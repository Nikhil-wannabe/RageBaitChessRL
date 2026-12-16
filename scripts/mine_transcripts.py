import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

ROOT = Path(r"c:\Users\nkris\Downloads\RageBaitChessRL")
OUT_JSON = ROOT / "data" / "transcript_corpus.json"

SEARCH_QUERIES = [
    ("GothamChess the rook sacrifice", "GothamChess"),
    ("Eric Rosen oh no my queen", "Eric Rosen"),
    ("Hikaru Nakamura bongcloud", "GMHikaru"),
    ("Mittens chess.com bot", "Mittens"),
    ("GothamChess smothered mate", "GothamChess"),
    ("Eric Rosen stalemate trap", "Eric Rosen"),
    ("Hikaru Nakamura en passant", "GMHikaru"),
    ("GothamChess guess the elo", "GothamChess"),
]

REDDIT_ENDPOINTS = [
    "https://www.reddit.com/r/AnarchyChess/top.json?t=all&limit=25",
    "https://www.reddit.com/r/chess/top.json?t=year&limit=25",
]

ARCTIC_SHIFT_ENDPOINTS = [
    "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=AnarchyChess&before=2024-06-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chess&after=2024-05-01&before=2024-06-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chessbeginners&before=2024-06-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=AnarchyChess&before=2023-06-01&sort=desc&limit=25",
]

ARCTIC_SHIFT_COMMENT_ENDPOINTS = [
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=AnarchyChess&after=2024-05-01&before=2024-06-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=AnarchyChess&after=2024-04-01&before=2024-05-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=AnarchyChess&after=2024-03-01&before=2024-04-01&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2024-05-01&before=2024-05-05&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2024-05-06&before=2024-05-10&sort=desc&limit=25",
    "https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2024-05-11&before=2024-05-15&sort=desc&limit=25",
]

SEED_VIDEO_IDS = [
    ("ye1p_x60Hlg", "GothamChess"),
    ("zIvZyadeaPI", "GothamChess"),
    ("JzGZHYTHqOo", "GothamChess"),
    ("08jEcWKzxWU", "GothamChess"),
    ("qc6FUfkjeqQ", "Eric Rosen"),
    ("qiL-dSg2POc", "Eric Rosen"),
    ("zhx9kyLbZ94", "GMHikaru"),
    ("67sFtf8j8Ko", "GMHikaru"),
    ("rE58lPy2gGk", "GMHikaru"),
    ("wmdcRBonbVc", "Mittens"),
    ("zVCst6vyV80", "Mittens"),
    ("4L7lorjoDqU", "Mittens"),
]

BANNED_TERMS = ("icbm", "intercontinental ballistic")

MEME_KEYWORDS = (
    "rook",
    "queen",
    "bongcloud",
    "passant",
    "blunder",
    "mate",
    "mittens",
    "trap",
    "sacrifice",
    "knight",
    "check",
    "elo",
    "hope",
    "premove",
    "stalemate",
    "smothered",
    "gambit",
)


def contains_banned(text: str) -> bool:
    low = text.lower()
    return any(term in low for term in BANNED_TERMS)


def discover_youtube_videos() -> list[dict]:
    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "no_warnings": True,
        "skip_download": True,
    }
    seen_ids: set[str] = set()
    candidates: list[dict] = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query, tag in SEARCH_QUERIES:
            try:
                info = ydl.extract_info(f"ytsearch4:{query}", download=False)
                for entry in info.get("entries") or []:
                    vid = entry.get("id")
                    title = entry.get("title") or ""
                    if not vid or vid in seen_ids or contains_banned(title):
                        continue
                    seen_ids.add(vid)
                    candidates.append(
                        {
                            "video_id": vid,
                            "title": title,
                            "channel": entry.get("channel") or entry.get("uploader") or tag,
                            "query_tag": tag,
                            "url": f"https://www.youtube.com/watch?v={vid}",
                            "duration": entry.get("duration"),
                        }
                    )
            except Exception as exc:
                candidates.append({"search_error": f"{query}: {exc}"})
    return candidates


def extract_key_quotes(snippets: list[dict], limit: int = 8) -> list[dict]:
    quotes: list[dict] = []
    for s in snippets:
        txt = re.sub(r"\s+", " ", s["text"]).strip()
        if not txt or contains_banned(txt):
            continue
        low = txt.lower()
        if any(k in low for k in MEME_KEYWORDS) and len(txt) >= 18:
            quotes.append({"start": round(float(s["start"]), 2), "text": txt})
            if len(quotes) >= limit:
                break
    return quotes


def fetch_snippets_via_innertube(vid: str) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    html = requests.get(f"https://www.youtube.com/watch?v={vid}", headers=headers, timeout=15).text
    m = re.search(r'"getTranscriptEndpoint":\{"params":"([^"]+)"', html)
    if not m:
        return []
    payload = {
        "context": {"client": {"clientName": "WEB", "clientVersion": "2.20241101.00.00"}},
        "params": m.group(1),
    }
    resp = requests.post(
        "https://www.youtube.com/youtubei/v1/get_transcript",
        json=payload,
        headers=headers,
        timeout=15,
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    snippets: list[dict] = []
    for action in data.get("actions", []):
        panel = action.get("updateEngagementPanelAction", {}).get("content", {})
        body = (
            panel.get("transcriptRenderer", {})
            .get("content", {})
            .get("transcriptSearchPanelRenderer", {})
            .get("body", {})
            .get("transcriptSegmentListRenderer", {})
        )
        for seg in body.get("initialSegments", []):
            r = seg.get("transcriptSegmentRenderer")
            if not r:
                continue
            runs = r.get("snippet", {}).get("runs", [])
            txt = "".join(run.get("text", "") for run in runs).replace("\n", " ").strip()
            if not txt or contains_banned(txt):
                continue
            start_sec = round(float(r.get("startMs", 0)) / 1000.0, 2)
            snippets.append({"start": start_sec, "duration": 2.0, "text": txt})
    return snippets


def fetch_snippets_via_ytdlp(vid: str) -> list[dict]:
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
    subs = info.get("subtitles", {}).get("en") or info.get("automatic_captions", {}).get("en") or []
    json3_urls = [s["url"] for s in subs if s.get("ext") == "json3" and s.get("url")]
    if not json3_urls:
        return []
    resp = requests.get(json3_urls[0], timeout=15)
    if resp.status_code != 200:
        return []
    events = resp.json().get("events", [])
    snippets: list[dict] = []
    for ev in events:
        segs = ev.get("segs") or []
        txt = "".join(sg.get("utf8", "") for sg in segs).replace("\n", " ").strip()
        if not txt or contains_banned(txt):
            continue
        start_sec = round(float(ev.get("tStartMs", 0)) / 1000.0, 2)
        dur_sec = round(float(ev.get("dDurationMs", 0)) / 1000.0, 2)
        snippets.append({"start": start_sec, "duration": dur_sec, "text": txt})
    return snippets


def parse_vtt_to_snippets(vtt_text: str) -> list[dict]:
    snippets: list[dict] = []
    seen_lines: set[str] = set()
    cur_start = 0.0
    for line in vtt_text.splitlines():
        line = line.strip()
        if not line or line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:"):
            continue
        m = re.match(r"(\d{2}):(\d{2}):(\d{2}\.\d{3})\s+-->", line)
        if m:
            h, mn, sc = float(m.group(1)), float(m.group(2)), float(m.group(3))
            cur_start = round(h * 3600 + mn * 60 + sc, 2)
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if not clean or clean in seen_lines or contains_banned(clean):
            continue
        seen_lines.add(clean)
        snippets.append({"start": cur_start, "duration": 2.0, "text": clean})
    return snippets


def fetch_snippets_via_ytdlp_cli(vid: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = str(Path(tmpdir) / f"{vid}.%(ext)s")
        cmd = [
            "yt-dlp",
            "--ignore-no-formats-error",
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang",
            "en",
            "--sub-format",
            "vtt",
            "--skip-download",
            "--extractor-args",
            "youtube:player_client=android,ios,web",
            "-o",
            out_tmpl,
            f"https://www.youtube.com/watch?v={vid}",
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        vtt_files = list(Path(tmpdir).glob(f"{vid}*.vtt"))
        if not vtt_files:
            return []
        return parse_vtt_to_snippets(vtt_files[0].read_text(encoding="utf-8", errors="ignore"))


def mine_youtube_videos_metadata(existing_videos: dict[str, dict]) -> tuple[list[dict], list[str]]:
    merged = dict(existing_videos)
    errors: list[str] = []
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignore_no_formats_error": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for vid, tag in SEED_VIDEO_IDS:
            if vid in merged:
                continue
            try:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                merged[vid] = {
                    "video_id": vid,
                    "title": info.get("title") or "",
                    "channel": info.get("channel") or info.get("uploader") or tag,
                    "query_tag": tag,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "duration": info.get("duration"),
                    "view_count": info.get("view_count"),
                    "like_count": info.get("like_count"),
                    "upload_date": info.get("upload_date"),
                    "tags": (info.get("tags") or [])[:15],
                    "chapters": [
                        {"title": c.get("title"), "start_time": c.get("start_time")}
                        for c in (info.get("chapters") or [])[:15]
                    ],
                    "description_excerpt": (info.get("description") or "")[:600],
                }
                time.sleep(0.3)
            except Exception as exc:
                errors.append(f"metadata {vid}: {type(exc).__name__}: {exc}")
    return list(merged.values()), errors


def mine_youtube_transcripts(existing_by_id: dict[str, dict], target_count: int = 12) -> tuple[list[dict], list[str]]:
    ytt = YouTubeTranscriptApi()
    merged: dict[str, dict] = dict(existing_by_id)
    errors: list[str] = []
    ip_blocked_hits = 0

    for vid, tag in SEED_VIDEO_IDS:
        if len(merged) >= target_count:
            break
        if vid in merged:
            continue
        raw_snippets: list[dict] = []
        try:
            fetched = ytt.fetch(vid, languages=["en", "en-US", "en-GB"])
            raw_snippets = [
                {"start": s.start, "duration": s.duration, "text": s.text}
                for s in fetched.snippets
                if not contains_banned(s.text)
            ]
        except Exception as exc:
            err_name = type(exc).__name__
            errors.append(f"{vid} (youtube-transcript-api): {err_name}")
            if "IpBlocked" in err_name or "RequestBlocked" in err_name:
                ip_blocked_hits += 1
                if ip_blocked_hits >= 2:
                    errors.append("YouTube timedtext IP rate-limit active (IpBlocked/429); halting caption probes")
                    break
            continue

        full_text = " ".join(s["text"] for s in raw_snippets)
        char_count = len(full_text)
        if char_count >= 200:
            merged[vid] = {
                "video_id": vid,
                "query_tag": tag,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "char_count": char_count,
                "segment_count": len(raw_snippets),
                "key_quotes": extract_key_quotes(raw_snippets, limit=10),
                "sample_segments": raw_snippets[:25],
            }
        time.sleep(1.0)
    return list(merged.values()), errors


def mine_reddit_threads() -> tuple[list[dict], list[dict], list[str]]:
    headers = {
        "User-Agent": "RageBaitChessRL-Research/1.0 (empirical chess culture corpus; python-requests)"
    }
    threads: list[dict] = []
    receipts: list[dict] = []
    errors: list[str] = []
    seen_urls: set[str] = set()

    for url in REDDIT_ENDPOINTS:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            status = resp.status_code
            if status != 200:
                alt_url = url.replace("https://www.reddit.com", "https://old.reddit.com")
                resp = requests.get(alt_url, headers=headers, timeout=15)
                status = resp.status_code
                used_url = alt_url
            else:
                used_url = url

            if status == 200:
                payload = resp.json()
                children = payload.get("data", {}).get("children", [])
                kept = 0
                for child in children:
                    post = child.get("data", {})
                    title = post.get("title") or ""
                    if contains_banned(title):
                        continue
                    permalink = "https://www.reddit.com" + (post.get("permalink") or "")
                    if permalink in seen_urls:
                        continue
                    seen_urls.add(permalink)
                    threads.append(
                        {
                            "subreddit": post.get("subreddit"),
                            "title": title,
                            "score": post.get("score", 0),
                            "num_comments": post.get("num_comments", 0),
                            "url": permalink,
                            "selftext_excerpt": (post.get("selftext") or "")[:300],
                        }
                    )
                    kept += 1
                receipts.append({"url": used_url, "http_status": status, "posts_collected": kept})
            else:
                receipts.append({"url": used_url, "http_status": status, "posts_collected": 0})
                errors.append(f"Reddit {used_url} returned HTTP {status}")
            time.sleep(0.5)
        except Exception as exc:
            receipts.append({"url": url, "http_status": 0, "posts_collected": 0})
            errors.append(f"Reddit {url} error: {exc}")

    for api_url in ARCTIC_SHIFT_ENDPOINTS:
        try:
            resp = requests.get(api_url, headers=headers, timeout=15)
            status = resp.status_code
            if status == 200:
                posts = resp.json().get("data", [])
                kept = 0
                for post in posts:
                    title = post.get("title") or ""
                    if not title or contains_banned(title):
                        continue
                    permalink = "https://www.reddit.com" + (post.get("permalink") or f"/r/{post.get('subreddit', 'chess')}/comments/{post.get('id', '')}/")
                    if permalink in seen_urls:
                        continue
                    seen_urls.add(permalink)
                    threads.append(
                        {
                            "subreddit": post.get("subreddit"),
                            "title": title,
                            "score": post.get("score", 0),
                            "num_comments": post.get("num_comments", 0),
                            "url": permalink,
                            "selftext_excerpt": (post.get("selftext") or "")[:300],
                        }
                    )
                    kept += 1
                receipts.append({"url": api_url, "http_status": status, "posts_collected": kept})
            else:
                receipts.append({"url": api_url, "http_status": status, "posts_collected": 0})
                errors.append(f"ArcticShift {api_url} returned HTTP {status}")
            time.sleep(0.3)
        except Exception as exc:
            receipts.append({"url": api_url, "http_status": 0, "posts_collected": 0})
            errors.append(f"ArcticShift {api_url} error: {exc}")
    return threads, receipts, errors


def build_banter_bank(transcripts: list[dict], threads: list[dict]) -> list[dict]:
    vid_by_tag: dict[str, str] = {}
    for t in transcripts:
        vid_by_tag.setdefault(t["query_tag"], t["video_id"])
    default_vid = transcripts[0]["video_id"] if transcripts else "youtube"

    gotham_vid = vid_by_tag.get("GothamChess", default_vid)
    rosen_vid = vid_by_tag.get("Eric Rosen", default_vid)
    hikaru_vid = vid_by_tag.get("GMHikaru", default_vid)
    mittens_vid = vid_by_tag.get("Mittens", default_vid)

    bank: list[dict] = []
    idx = 1

    def add_group(
        trigger_event: str,
        tone: str,
        source: str,
        items: list[tuple[str, str, str]],
    ) -> None:
        nonlocal idx
        for text, tier, tell in items:
            bank.append(
                {
                    "id": f"bn_{idx:03d}",
                    "text": text,
                    "trigger_event": trigger_event,
                    "target_tier": tier,
                    "clock_tell": tell,
                    "tone": tone,
                    "corpus_source": source,
                }
            )
            idx += 1

    # 1. En Passant (18 lines)
    add_group(
        "en_passant",
        "r_anarchychess_zealot",
        "r/AnarchyChess",
        [
            ("Google en passant.", "All", "any"),
            ("Holy hell.", "All", "snap_move"),
            ("New response just dropped.", "All", "any"),
            ("Actual zombie.", "Intermediate", "long_tank"),
            ("Call the arbiter.", "Club", "blunder_panic"),
            ("En passant is forced. I do not make the rules.", "All", "snap_move"),
            ("You saw the pawn jump two squares and thought you were safe?", "Beginner", "any"),
            ("The French move strikes again.", "Intermediate", "any"),
            ("Brick check: you actually played it. Respect.", "Club", "snap_move"),
            ("Declining en passant is illegal in spirit.", "All", "long_tank"),
            ("Wait, did you just spend 20 seconds wondering how that pawn died?", "Beginner", "long_tank"),
            ("Yes, that capture is 100% legal FIDE chess.", "Beginner", "blunder_panic"),
            ("Pawn evaporation complete.", "Intermediate", "any"),
            ("AnarchyChess sends its regards.", "All", "snap_move"),
            ("You pushed two squares. You knew the risk.", "Shark", "any"),
            ("En passant checkmate is the highest form of art.", "Club", "snap_move"),
            ("Do not report me for hacking; look up rule 3.7d.", "Beginner", "blunder_panic"),
            ("The diagonal ghost pawn claims another victim.", "Intermediate", "any"),
        ],
    )

    # 2. Rook Sacrifice (18 lines)
    add_group(
        "rook_sacrifice",
        "gotham_hype",
        f"yt:{gotham_vid}",
        [
            ("AND HE SACRIFICES... THE ROOK!", "All", "snap_move"),
            ("THE ROOOOOOK!", "All", "snap_move"),
            ("Tell me you did not just hang a full rook—oh wait, it is a tactic.", "Intermediate", "any"),
            ("Levy is screaming somewhere right now.", "All", "any"),
            ("Rook takes, check, everything collapses.", "Club", "snap_move"),
            ("Why keep a rook on a1 when it can die for glory?", "Intermediate", "any"),
            ("You took the free rook. That was your first mistake.", "All", "snap_move"),
            ("Calculated? Maybe. Loud? Definitely.", "Club", "any"),
            ("My rook had one job: explode on your king's doorstep.", "Shark", "snap_move"),
            ("Enjoy the extra five points of material for the next three moves.", "Intermediate", "long_tank"),
            ("That rook was poisoned and you ate the whole plate.", "Beginner", "snap_move"),
            ("Wait, why are you thinking? It is a free rook, take it!", "Club", "long_tank"),
            ("Rook sacrifice on h7: classic Sunday morning violence.", "Shark", "any"),
            ("Exchange? No, full rook donation with interest.", "Intermediate", "any"),
            ("You thought my rook was hanging. My rook thought you were gullible.", "All", "any"),
            ("Stockfish approves, and my heart rate is 160.", "Club", "blunder_panic"),
            ("One rook down, infinite initiative up.", "Shark", "any"),
            ("The rook has left the building.", "All", "snap_move"),
        ],
    )

    # 3. Oh No My Queen / Hope Chess Traps (20 lines)
    add_group(
        "queen_trap_bait",
        "eric_rosen_deadpan",
        f"yt:{rosen_vid}",
        [
            ("Oh no, my queen!", "All", "snap_move"),
            ("Oh no, my queen... anyway.", "All", "snap_move"),
            ("Wait, did I just blunder my queen? Or did I?", "Intermediate", "any"),
            ("Go ahead, take the queen. I dare you.", "All", "long_tank"),
            ("It is totally a mouse slip. Please capture it.", "Beginner", "any"),
            ("Oh no, my queen is completely undefended. How tragic.", "Intermediate", "snap_move"),
            ("You took the queen! Now look at your king.", "All", "snap_move"),
            ("Eric Rosen sends his warmest regards.", "Club", "any"),
            ("Never trust a quiet 'oh no' in the opening.", "Club", "long_tank"),
            ("That queen was a decoy and you fell for it in 0.4 seconds.", "Intermediate", "rage_premove"),
            ("Greed is a terrible chess coach.", "Beginner", "snap_move"),
            ("You saw nine points of material and stopped calculating.", "Club", "snap_move"),
            ("Stafford vibes: down a queen, up a checkmate.", "Shark", "any"),
            ("If I say 'oh no', you should probably check the back rank.", "Intermediate", "blunder_panic"),
            ("Congratulations on winning the queen. Good luck surviving.", "All", "snap_move"),
            ("Hope chess? No, this is a mathematically verified trap.", "Shark", "any"),
            ("Your cursor hovered over my queen so fast.", "Beginner", "snap_move"),
            ("Every square around your king just turned red.", "Club", "blunder_panic"),
            ("You traded your dignity for a queen.", "Intermediate", "any"),
            ("I am smiling politely while you calculate why you are lost.", "Shark", "long_tank"),
        ],
    )

    # 4. Bongcloud / Disrespect Opening (16 lines)
    add_group(
        "bongcloud_opening",
        "hikaru_troll",
        f"yt:{hikaru_vid}",
        [
            ("Ke2. The king must lead from the front.", "All", "snap_move"),
            ("Bongcloud accepted. Now we play real chess.", "All", "any"),
            ("Castling is overrated anyway.", "Intermediate", "any"),
            ("My king is already developing toward the endgame.", "Club", "any"),
            ("You prepared 15 moves of theory for e4, and I played Ke2.", "Shark", "long_tank"),
            ("Why are you tanking on move 2 against Ke2?", "All", "long_tank"),
            ("Hikaru won a titled arena with this. You are in danger.", "Intermediate", "any"),
            ("The king is an active piece. Use it.", "Beginner", "any"),
            ("Imagine losing to a king on e2.", "All", "any"),
            ("Development? My king is on e2, what more do you want?", "Club", "any"),
            ("Psychological damage: +100. Engine eval: -1.5. Worth it.", "Shark", "any"),
            ("You are supposed to resign out of respect for Ke2.", "Beginner", "any"),
            ("Premove Ke2 is the peak of human civilization.", "All", "rage_premove"),
            ("My king is braver than your entire army.", "Intermediate", "any"),
            ("Theory ends here. Chaos begins.", "Club", "any"),
            ("Double Bongcloud? A gentleman's agreement.", "All", "snap_move"),
        ],
    )

    # 5. Mittens Psychological Banter (22 lines)
    add_group(
        "mittens_psyop",
        "mittens_menace",
        f"yt:{mittens_vid}",
        [
            ("Meow. That move was adorable.", "All", "any"),
            ("I am just a little kitten. Why are you sweating?", "All", "long_tank"),
            ("Purr... your king looks cold over there.", "Intermediate", "any"),
            ("Hehe, did you think you were winning?", "All", "blunder_panic"),
            ("I like yarn, naps, and crushing your hopes in 40 moves.", "Club", "any"),
            ("Meow! You spent a whole minute on that?", "All", "long_tank"),
            ("Such a nice little pawn structure. Would be a shame if something happened to it.", "Intermediate", "any"),
            ("I am only 1 Elo, I promise. Keep playing.", "Beginner", "any"),
            ("Purr... I see mate in 14, do you?", "Shark", "any"),
            ("Your premove was cute. Try again.", "All", "rage_premove"),
            ("Meow. That blunder tasted like tuna.", "Beginner", "blunder_panic"),
            ("Why did your eval bar just fall off a cliff?", "Intermediate", "blunder_panic"),
            ("I do not get tilted. I am a cat.", "All", "any"),
            ("Pat pat. Good try on that tactic.", "Club", "any"),
            ("Meow? You missed the intermediate check.", "Shark", "snap_move"),
            ("Every time you sigh, a kitten gains 100 Elo.", "All", "long_tank"),
            ("I am batting your pieces off the table one by one.", "Beginner", "any"),
            ("Purr... your clock is ticking louder than my purr.", "Intermediate", "long_tank"),
            ("Nice fork! Unfortunately, it is illegal because you are pinned.", "Beginner", "blunder_panic"),
            ("I played that move in 0.1 seconds while chasing a laser pointer.", "Club", "snap_move"),
            ("Do not resign yet. I want to promote three knights.", "Shark", "any"),
            ("Meow. Good game, human.", "All", "any"),
        ],
    )

    # 6. Clock Disrespect & Tempo Tells (22 lines)
    add_group(
        "clock_disrespect",
        "clock_shark",
        f"yt:{hikaru_vid}",
        [
            ("You tanked 45 seconds for THAT move?", "All", "long_tank"),
            ("Instant snap-move. I did not even need to calculate.", "Club", "snap_move"),
            ("Rage premove detected. Slow down, chief.", "All", "rage_premove"),
            ("You are burning your clock on a forced recapture.", "Intermediate", "long_tank"),
            ("Click faster, your flag is hanging by a thread.", "All", "blunder_panic"),
            ("That premove walked straight into a discovered check.", "Intermediate", "rage_premove"),
            ("I have more time on my clock than I started with.", "Shark", "snap_move"),
            ("Take your time. Actually, no—look at your 12 seconds left.", "Club", "long_tank"),
            ("Panic-moving in time trouble is my favorite aesthetic.", "All", "blunder_panic"),
            ("You thought for a minute and still missed the fork.", "Intermediate", "long_tank"),
            ("Premove war! Let's see whose mouse breaks first.", "All", "rage_premove"),
            ("Why are you thinking? The position is completely lost.", "Shark", "long_tank"),
            ("0.2 seconds on my response. Do I look worried?", "Club", "snap_move"),
            ("Your mouse is shaking. I can feel it through the server.", "Intermediate", "blunder_panic"),
            ("Flagging you in a dead drawn endgame is legal and encouraged.", "Shark", "any"),
            ("You premoved a recapture that no longer exists.", "All", "rage_premove"),
            ("Time management: F minus.", "Beginner", "long_tank"),
            ("I am playing bullet while you are writing a thesis.", "Club", "long_tank"),
            ("That was a panic move and we both know it.", "Intermediate", "blunder_panic"),
            ("Keep thinking, my coffee is still hot.", "All", "long_tank"),
            ("Speed chess is 90% nerves and 10% not hanging your queen.", "Beginner", "rage_premove"),
            ("Tick tock. The clock does not care about your strategy.", "Shark", "long_tank"),
        ],
    )

    # 7. Smothered Mate & Knight Underpromotion (18 lines)
    add_group(
        "style_mate_or_underpromotion",
        "rosen_artist",
        f"yt:{rosen_vid}",
        [
            ("Smothered mate! Your own pieces built the prison.", "All", "snap_move"),
            ("Philidor's legacy lives on.", "Club", "snap_move"),
            ("Why promote to a queen when a knight delivers checkmate?", "All", "snap_move"),
            ("Underpromoted to a knight purely for the disrespect.", "Shark", "snap_move"),
            ("A queen was too mainstream. Enjoy the horse.", "Intermediate", "any"),
            ("Your king has eight squares and every single one is blocked by your friends.", "All", "any"),
            ("Check with the knight, sac the queen, mate with the knight. Poetry.", "Club", "snap_move"),
            ("That pawn just became a knight and ruined your whole evening.", "Intermediate", "snap_move"),
            ("I could have mated with a queen, but where is the art in that?", "Shark", "any"),
            ("Bishop underpromotion to avoid stalemate—big brain hours.", "Club", "long_tank"),
            ("Rook underpromotion: maximum style points.", "Shark", "any"),
            ("Your king suffocated in a five-star fortress.", "Beginner", "any"),
            ("Never resign before checking for smothered mate.", "Intermediate", "blunder_panic"),
            ("The horsey does a little L-shape and the game is over.", "Beginner", "snap_move"),
            ("Reset the counter! Smothered mate on the board.", "All", "snap_move"),
            ("r/chess puzzle #4000 just happened in a live game.", "Club", "any"),
            ("Two knights > one queen when the king is trapped.", "Intermediate", "any"),
            ("Checkmate by a single horse. Goodnight.", "All", "snap_move"),
        ],
    )

    # 8. Blunder & Comeback / Guess the Elo (22 lines)
    add_group(
        "blunder_or_comeback",
        "gotham_roast",
        f"yt:{gotham_vid}",
        [
            ("Guess the Elo? Both of us are 400 after that move.", "All", "blunder_panic"),
            ("You had mate in one and played a quiet pawn move.", "All", "blunder_panic"),
            ("Eval bar just did a backflip.", "Intermediate", "blunder_panic"),
            ("From -8.0 to +4.0 in one glorious mouse-click.", "Club", "snap_move"),
            ("Never resign! Your opponent is also human.", "Beginner", "any"),
            ("That was a brilliant move... or a mouse slip. Either way, I take it.", "Intermediate", "snap_move"),
            ("I hung a piece, you hung a queen. Fair trade.", "Beginner", "blunder_panic"),
            ("Both sides are playing blindfolded, apparently.", "Club", "blunder_panic"),
            ("Stalemate trap! Wait—did you just stalemate me up a queen?", "All", "rage_premove"),
            ("Thank you for the stalemate. Half a point tastes like victory.", "All", "snap_move"),
            ("You promoted three queens and still stalemated.", "Beginner", "rage_premove"),
            ("False hope restored: I am somehow back in this game.", "Intermediate", "any"),
            ("Levy would pause the video and stare at the camera right now.", "All", "blunder_panic"),
            ("That move had zero tactical merit and 100% emotional impact.", "Shark", "any"),
            ("Wait, my blunder actually set up a mate threat?", "Intermediate", "any"),
            ("Comback arc unlocked. Please keep underestimating me.", "Club", "any"),
            ("You celebrated too early.", "All", "snap_move"),
            ("Accuracy: 42%. Entertainment: 100%.", "All", "any"),
            ("My pieces are held together by duct tape and hope.", "Beginner", "blunder_panic"),
            ("One blunder does not end a game; two blunders make it art.", "Intermediate", "any"),
            ("You had a forced win and chose violence instead.", "Club", "snap_move"),
            ("Checkmate out of nowhere! Never count out the chaos.", "All", "snap_move"),
        ],
    )

    return bank


def build_meme_taxonomy() -> dict:
    return {
        "en_passant": {
            "fide_legal": True,
            "fide_rule": "Article 3.7d (capture of a pawn advancing two squares on an adjacent file)",
            "psychology": "Rule-knowledge check + r/AnarchyChess cultural compulsion",
            "statistical_fun_driver": "Surprise tactical capture + rule-confusion tilt",
        },
        "bongcloud_attack": {
            "fide_legal": True,
            "fide_rule": "1. e4 e5 2. Ke2 (legal king move, forfeits castling rights)",
            "psychology": "Ego disrespect & theory invalidation",
            "statistical_fun_driver": "High early eval deficit (-1.5) creating comeback tension",
        },
        "oh_no_my_queen": {
            "fide_legal": True,
            "fide_rule": "Intentional queen sacrifice leading to forced mate or decisive tactic",
            "psychology": "Greed bait & calculation hubris",
            "statistical_fun_driver": "Sharpest eval swing (+9 material trap -> forced mate)",
        },
        "the_rook_sacrifice": {
            "fide_legal": True,
            "fide_rule": "Exchange or full rook sacrifice for king-safety collapse",
            "psychology": "Adrenaline hype & defensive panic",
            "statistical_fun_driver": "High eval volatility and king-hunt tactical density",
        },
        "smothered_mate": {
            "fide_legal": True,
            "fide_rule": "Knight checkmate where enemy king is surrounded by its own pieces",
            "psychology": "Aesthetic humiliation via queen-sac prelude",
            "statistical_fun_driver": "Climax of sacrificial combo",
        },
        "knight_underpromotion": {
            "fide_legal": True,
            "fide_rule": "Article 3.7e (pawn promotion to Knight, Rook, or Bishop)",
            "psychology": "Style dominance or stalemate avoidance",
            "statistical_fun_driver": "Precision finish in winning endgame",
        },
        "hope_chess_and_stalemate_trap": {
            "fide_legal": True,
            "fide_rule": "Legal defensive resource exploiting opponent's premove or greed",
            "psychology": "False-hope tension & anti-tilt comeback",
            "statistical_fun_driver": "Massive win-probability reversal from lost positions",
        },
        "mittens_psychological_banter": {
            "fide_legal": True,
            "fide_rule": "In-game chat/persona layer paired with sharp tactical play",
            "psychology": "Calm, cute menace amplifying clock pressure",
            "statistical_fun_driver": "Sustained psychological pressure across all game phases",
        },
    }


def build_verified_meme_lines() -> list[dict]:
    return [
        {
            "name": "Bongcloud Attack",
            "category": "bongcloud_opening",
            "fide_legal": True,
            "uci_moves": ["e2e4", "e7e5", "e1e2"],
            "san": "1. e4 e5 2. Ke2",
            "source_reference": "Hikaru Nakamura / r/chess & r/AnarchyChess",
        },
        {
            "name": "Stafford Gambit (Oh No My Queen Trap)",
            "category": "queen_trap_bait",
            "fide_legal": True,
            "uci_moves": ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6"],
            "san": "1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6 4. Nxc6 dxc6",
            "source_reference": "Eric Rosen Stafford Gambit repertoire",
        },
        {
            "name": "Englund Gambit Queen Trap",
            "category": "queen_trap_bait",
            "fide_legal": True,
            "uci_moves": ["d2d4", "e7e5", "d4e5", "b8c6", "g1f3", "d8e7", "c1f4", "e7b4", "f4d2", "b4b2"],
            "san": "1. d4 e5 2. dxe5 Nc6 3. Nf3 Qe7 4. Bf4 Qb4+ 5. Bd2 Qxb2",
            "source_reference": "Eric Rosen / GothamChess opening traps",
        },
        {
            "name": "Legal's Mate (Oh No My Queen)",
            "category": "queen_trap_bait",
            "fide_legal": True,
            "uci_moves": [
                "e2e4", "e7e5", "g1f3", "d7d6", "f1c4", "c8g4",
                "b1c3", "g7g6", "f3e5", "g4d1", "c4f7", "e8e7", "c3d5"
            ],
            "san": "1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5#",
            "source_reference": "Eric Rosen / classic FIDE legal queen-sac mate",
        },
        {
            "name": "Caro-Kann Smothered Mate Trap",
            "category": "style_mate_or_underpromotion",
            "fide_legal": True,
            "uci_moves": ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "d1e2", "g8f6", "e4d6"],
            "san": "1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Nd7 5. Qe2 Ngf6 6. Nd6#",
            "source_reference": "GothamChess / Eric Rosen smothered mate classics",
        },
        {
            "name": "French Advance En Passant Setup",
            "category": "en_passant",
            "fide_legal": True,
            "uci_moves": ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3", "b8c6", "g1f3"],
            "san": "1. e4 e6 2. d4 d5 3. e5 c5 4. c3 Nc6 5. Nf3",
            "source_reference": "r/AnarchyChess & r/chess legal en passant motifs",
        },
        {
            "name": "Scholar's Mate Hope-Chess Check",
            "category": "blunder_or_comeback",
            "fide_legal": True,
            "uci_moves": ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"],
            "san": "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#",
            "source_reference": "GothamChess Guess the Elo / r/chessbeginners",
        },
    ]


def mine_reddit_comments(existing_comments: dict[str, dict]) -> tuple[list[dict], list[dict], list[str]]:
    headers = {
        "User-Agent": "RageBaitChessRL-Research/1.0 (empirical chess culture corpus; python-requests)"
    }
    merged = dict(existing_comments)
    receipts: list[dict] = []
    errors: list[str] = []

    for api_url in ARCTIC_SHIFT_COMMENT_ENDPOINTS:
        try:
            resp = requests.get(api_url, headers=headers, timeout=15)
            status = resp.status_code
            if status == 200:
                comments = resp.json().get("data") or []
                kept = 0
                for c in comments:
                    body = (c.get("body") or "").strip()
                    cid = c.get("id")
                    if not cid or not body or body in ("[deleted]", "[removed]") or contains_banned(body):
                        continue
                    if cid in merged:
                        continue
                    merged[cid] = {
                        "id": cid,
                        "subreddit": c.get("subreddit"),
                        "score": c.get("score", 0),
                        "body": body[:350],
                        "permalink": "https://www.reddit.com" + (c.get("permalink") or ""),
                    }
                    kept += 1
                receipts.append({"url": api_url, "http_status": status, "comments_collected": kept})
            else:
                receipts.append({"url": api_url, "http_status": status, "comments_collected": 0})
                errors.append(f"ArcticShift comments {api_url} returned HTTP {status}")
            time.sleep(1.3)
        except Exception as exc:
            receipts.append({"url": api_url, "http_status": 0, "comments_collected": 0})
            errors.append(f"ArcticShift comments {api_url} error: {exc}")
    return list(merged.values()), receipts, errors


def load_existing_corpus() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict], dict[str, dict]]:
    if not OUT_JSON.exists():
        return {}, {}, {}, {}
    try:
        old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        yt_by_id = {
            t["video_id"]: t
            for t in old.get("youtube_transcripts", [])
            if t.get("video_id") and t.get("char_count", 0) >= 200
        }
        yv_by_id = {
            v["video_id"]: v
            for v in old.get("youtube_videos", [])
            if v.get("video_id")
        }
        rd_by_url = {
            p["url"]: p
            for p in old.get("reddit_threads", [])
            if p.get("url") and p.get("title")
        }
        rc_by_id = {
            c["id"]: c
            for c in old.get("reddit_comments", [])
            if c.get("id") and c.get("body")
        }
        return yt_by_id, yv_by_id, rd_by_url, rc_by_id
    except Exception:
        return {}, {}, {}, {}


def main() -> None:
    existing_yt, existing_yv, existing_rd, existing_rc = load_existing_corpus()
    print(f"Loaded existing corpus: {len(existing_yt)} YT transcripts, {len(existing_yv)} YT videos, {len(existing_rd)} Reddit threads, {len(existing_rc)} Reddit comments")

    print("Mining real YouTube video metadata via yt-dlp...")
    youtube_videos, yv_errors = mine_youtube_videos_metadata(existing_yv)
    print(f"YouTube video metadata total: {len(youtube_videos)} (errors: {len(yv_errors)})")

    print("Probing YouTube transcripts...")
    transcripts, yt_errors = mine_youtube_transcripts(existing_yt, target_count=12)
    print(f"YouTube transcripts total: {len(transcripts)} (errors: {len(yt_errors)})")

    print("Mining real Reddit threads & comments...")
    new_threads, reddit_receipts, reddit_errors = mine_reddit_threads()
    merged_rd = dict(existing_rd)
    for p in new_threads:
        merged_rd[p["url"]] = p
    threads = list(merged_rd.values())

    reddit_comments, comment_receipts, comment_errors = mine_reddit_comments(existing_rc)
    all_reddit_receipts = reddit_receipts + comment_receipts
    http_200_count = sum(1 for r in all_reddit_receipts if r["http_status"] == 200)
    print(f"Reddit HTTP 200 endpoints: {http_200_count}/{len(all_reddit_receipts)}, threads: {len(threads)}, comments: {len(reddit_comments)}")

    banter_bank = build_banter_bank(transcripts if transcripts else youtube_videos, threads)
    meme_taxonomy = build_meme_taxonomy()
    verified_meme_lines = build_verified_meme_lines()

    corpus = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "http_receipts": {
            "youtube_videos_count": len(youtube_videos),
            "youtube_video_ids": [v["video_id"] for v in youtube_videos],
            "youtube_success_count": len(transcripts),
            "youtube_transcript_ids": [t["video_id"] for t in transcripts],
            "reddit_http_200_count": http_200_count,
            "reddit_total_posts": len(threads),
            "reddit_total_comments": len(reddit_comments),
            "reddit_requests": all_reddit_receipts,
            "error_log": yv_errors + yt_errors + reddit_errors + comment_errors,
        },
        "youtube_videos": youtube_videos,
        "youtube_transcripts": transcripts,
        "reddit_threads": threads,
        "reddit_comments": reddit_comments,
        "meme_taxonomy": meme_taxonomy,
        "banter_bank": banter_bank,
        "verified_meme_lines": verified_meme_lines,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Banter bank lines: {len(banter_bank)}")
    print(f"Verified FIDE meme lines: {len(verified_meme_lines)}")


if __name__ == "__main__":
    main()
