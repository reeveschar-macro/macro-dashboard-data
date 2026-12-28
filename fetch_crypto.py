import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://api.alternative.me/fng/?limit=90"
OUTPUT_PATH = Path("crypto.json")
TIMEOUT = 20


def fetch_fng(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "macro-dashboard-data/1.0"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def find_prior_score(rows: list[dict], latest_ts: int, days_back: int) -> dict | None:
    target_ts = latest_ts - (days_back * 86400)
    # Match exact UTC midnight day or closest earlier reading within 3 days
    candidates = [r for r in rows if r["timestamp"] <= target_ts]
    if not candidates:
        return None
    closest = candidates[0]  # rows are sorted newest-first
    if (target_ts - closest["timestamp"]) > (3 * 86400):
        return None
    return {
        "date": closest["date"],
        "score": closest["score"],
        "classification": closest["classification"],
    }


def compute_streak(rows: list[dict]) -> dict:
    current_label = rows[0]["classification"]
    days = 0
    for row in rows:
        if row["classification"] == current_label:
            days += 1
        else:
            break
    return {
        "classification": current_label,
        "days": days,
        "capped_at_window": days == len(rows),
    }


def main() -> None:
    try:
        raw = fetch_fng(API_URL)
    except Exception as exc:
        print(f"Fetch failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if raw.get("metadata", {}).get("error"):
        print(f"API error: {raw['metadata']['error']}", file=sys.stderr)
        sys.exit(1)

    entries = raw.get("data", [])
    if not entries:
        print("API returned empty data array.", file=sys.stderr)
        sys.exit(1)

    parsed = []
    for item in entries:
        ts = int(item["timestamp"])
        parsed.append({
            "date": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"),
            "timestamp": ts,
            "score": int(item["value"]),
            "classification": item["value_classification"],
        })

    # Sort newest-first so index 0 is the latest reading
    parsed.sort(key=lambda r: r["timestamp"], reverse=True)
    latest = parsed[0]

    time_until_update = None
    for item in entries:
        if int(item["timestamp"]) == latest["timestamp"]:
            raw_countdown = item.get("time_until_update")
            if raw_countdown is not None and str(raw_countdown).isdigit():
                time_until_update = int(raw_countdown)
            break

    avg_7d = round(sum(r["score"] for r in parsed[:7]) / min(7, len(parsed)), 1)
    avg_30d = round(sum(r["score"] for r in parsed[:30]) / min(30, len(parsed)), 1)
    scores_window = [r["score"] for r in parsed]

    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Alternative.me Crypto Fear & Greed Index",
        "source_url": "https://alternative.me/crypto/fear-and-greed-index/",
        "current": {
            "date": latest["date"],
            "score": latest["score"],
            "classification": latest["classification"],
            "streak": compute_streak(parsed),
            "next_update_in_seconds": time_until_update,
        },
        "comparisons": {
            "yesterday": find_prior_score(parsed, latest["timestamp"], 1),
            "last_week": find_prior_score(parsed, latest["timestamp"], 7),
            "last_month": find_prior_score(parsed, latest["timestamp"], 30),
        },
        "summary": {
            "avg_7d": avg_7d,
            "avg_30d": avg_30d,
            "min_window": min(scores_window),
            "max_window": max(scores_window),
            "window_days": len(parsed),
        },
        # Oldest-to-newest array ready for line/area charts
        "history": list(reversed(parsed)),
    }

    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUTPUT_PATH} ({len(parsed)} days; "
        f"latest {latest['date']} = {latest['score']} {latest['classification']})"
    )


if __name__ == "__main__":
    main()
