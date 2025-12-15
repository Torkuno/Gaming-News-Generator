""
Usage:
    python data_collection.py collect --out_raw data/raw/gaming_news_raw.json --max_per_source 200 --min_words 150 --delay_s 1.0 --timeout_s 12.0
    python data_collection.py build --raw_json data/raw/gaming_news_raw.json   --out_dir data/processed
"""


import argparse
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
import feedparser
from bs4 import BeautifulSoup

GAMING_NEWS_SOURCES = {
    "IGN": {"rss": "https://feeds.feedburner.com/ign/all", "base_url": "https://www.ign.com"},
    "GameSpot": {"rss": "https://www.gamespot.com/feeds/news/", "base_url": "https://www.gamespot.com"},
    "Polygon": {"rss": "https://www.polygon.com/rss/index.xml", "base_url": "https://www.polygon.com"},
    "Kotaku": {"rss": "https://kotaku.com/rss", "base_url": "https://kotaku.com"},
    "PC Gamer": {"rss": "https://www.pcgamer.com/rss/", "base_url": "https://www.pcgamer.com"},
    "Eurogamer": {"rss": "https://www.eurogamer.net/?format=rss", "base_url": "https://www.eurogamer.net"},
    "Rock Paper Shotgun": {"rss": "https://www.rockpapershotgun.com/feed", "base_url": "https://www.rockpapershotgun.com"},
}

def ensure_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def fetch_rss_entries(source_name, rss_url, max_items):
    try:
        feed = feedparser.parse(rss_url)
        out = []
        for entry in feed.entries[:max_items]:
            out.append({
                "source": source_name,
                "title": (entry.get("title") or "").strip(),
                "link": (entry.get("link") or "").strip(),
                "published": (entry.get("published") or "").strip(),
                "summary": (entry.get("summary") or "").strip(),
                "collected_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            })
        return out
    except Exception as e:
        print(f"[rss] {source_name}: failed: {e}")
        return []

def clean_html_to_text(html_bytes):
    soup = BeautifulSoup(html_bytes, "html.parser")

    # Remove noisy elements
    for element in soup(["script", "style", "nav", "footer", "aside", "iframe", "noscript", "header", "form"]):
        element.decompose()

    # Remove common junk selectors
    junk_selectors = [
        ".social-share", ".related-articles", ".tags", ".author-bio", ".comments",
        ".advertisement", ".newsletter", ".video-player", ".breadcrumb",
        "[class*='share']", "[class*='social']", "[class*='advert']", "[id*='advert']",
        "[class*='cookie']", "[id*='cookie']",
    ]
    for sel in junk_selectors:
        for el in soup.select(sel):
            try:
                el.decompose()
            except Exception:
                pass

    # Prefer typical article containers
    selectors = ["article", ".article-content", ".article-body", ".content", "main", ".post-content", ".entry-content"]
    content = None
    for sel in selectors:
        el = soup.select_one(sel)
        if el:
            content = el.get_text(separator=" ", strip=True)
            break
    if not content:
        content = soup.get_text(separator=" ", strip=True)

    # Normalize whitespace
    content = re.sub(r"\s+", " ", content).strip()

    # Remove common artifacts
    artifacts = [
        r"Watch on YouTube",
        r"Image credit:.*?(?=\s[A-Z]|$)",
        r"Published on.*?(?=\s[A-Z]|$)",
        r"Follow us on.*?(?=\s[A-Z]|$)",
        r"Share on.*?(?=\s[A-Z]|$)",
        r"Subscribe to.*?(?=\s[A-Z]|$)",
        r"Read more:.*?(?=\s[A-Z]|$)",
        r"View gallery.*?(?=\s[A-Z]|$)",
        r"comments?(?=\s|$)",
        r"\d+\s*min read",
        r"Sign in",
        r"Sign up",
        r"Cookie policy",
        r"Privacy policy",
        r"Terms of service",
    ]
    for a in artifacts:
        content = re.sub(a, " ", content, flags=re.IGNORECASE)

    # Strip URLs
    content = re.sub(r"http\S+|www\.\S+", " ", content)
    content = re.sub(r"\s+", " ", content).strip()
    return content

def fetch_article_text(url, headers, timeout_s):
    try:
        resp = requests.get(url, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return clean_html_to_text(resp.content)
    except Exception:
        return None

def collect_all_sources(
    sources,
    max_per_source=200,
    min_words=150,
    delay_s=1.0,
    timeout_s=12,
):
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome Safari"}
    articles = []
    for name, info in sources.items():
        print(f"\n[collect] {name}")
        entries = fetch_rss_entries(name, info["rss"], max_per_source)

        kept = 0
        failed = 0
        too_short = 0

        for e in entries:
            if delay_s:
                time.sleep(delay_s)

            url = e.get("link") or ""
            if not url.startswith("http"):
                failed += 1
                continue

            text = fetch_article_text(url, headers, timeout_s)
            if not text:
                failed += 1
                continue

            wc = len(text.split())
            if wc < min_words:
                too_short += 1
                continue

            e["content"] = text
            e["word_count"] = wc
            articles.append(e)
            kept += 1

        print(f"  kept={kept} too_short={too_short} failed={failed}")
    return articles

def save_raw_json(articles, out_path):
    ensure_dirs(os.path.dirname(out_path) or ".")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"[save] raw -> {out_path} ({len(articles)} articles)")

def normalize_text(text):
    text = re.sub(r"<[^>]+>", " ", text)   # stray tags
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_training_example(article):
    title = (article.get("title") or "").strip()
    content = normalize_text(article.get("content") or "")
    source = (article.get("source") or "").strip()
    published = (article.get("published") or "").strip()
    link = (article.get("link") or "").strip()
    domain = urlparse(link).netloc if link else ""

    # Keep it consistent across dataset:
    # Model learns: metadata + instruction => article body
    meta = {
        "source": source,
        "domain": domain,
        "title": title,
        "published": published,
        "source_url": link,
    }

    prompt = (
        "### METADATA\n"
        + json.dumps(meta, ensure_ascii=False)
        + "\n### INSTRUCTION\n"
        + f"Write a gaming news article with the title: {title}\n"
        + "### ARTICLE\n"
        + content.strip()
        + "\n"
    )
    return prompt

def split_train_val_test(items, train_ratio=0.9, val_ratio=0.05, seed=42):
    items = list(items)
    random.Random(seed).shuffle(items)
    n = len(items)
    a = int(n * train_ratio)
    b = int(n * (train_ratio + val_ratio))
    return items[:a], items[a:b], items[b:]

def write_jsonl_text(items, out_path):
    ensure_dirs(os.path.dirname(out_path) or ".")
    with open(out_path, "w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def build_processed_splits(raw_articles, out_dir, min_words=150, seed=42):
    ensure_dirs(out_dir)

    usable = []
    skipped = 0
    for a in raw_articles:
        title = (a.get("title") or "").strip()
        content = (a.get("content") or "").strip()
        if not title or not content:
            skipped += 1
            continue
        if len(content.split()) < min_words:
            skipped += 1
            continue

        usable.append({"text": build_training_example(a)})

    train, val, test = split_train_val_test(usable, seed=seed)
    train_path = os.path.join(out_dir, "train.jsonl")
    val_path = os.path.join(out_dir, "val.jsonl")
    test_path = os.path.join(out_dir, "test.jsonl")

    write_jsonl_text(train, train_path)
    write_jsonl_text(val, val_path)
    write_jsonl_text(test, test_path)

    print(f"[build] usable={len(usable)} skipped={skipped}")
    print(f"[build] wrote:\n  {train_path}\n  {val_path}\n  {test_path}")

def cmd_collect(args):
    articles = collect_all_sources(
        GAMING_NEWS_SOURCES,
        max_per_source=args.max_per_source,
        min_words=args.min_words,
        delay_s=args.delay_s,
        timeout_s=args.timeout_s,
    )
    save_raw_json(articles, args.out_raw)

def cmd_build(args):
    with open(args.raw_json, "r", encoding="utf-8") as f:
        raw_articles = json.load(f)
    build_processed_splits(
        raw_articles,
        out_dir=args.out_dir,
        min_words=args.min_words,
        seed=args.seed,
    )

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--out_raw", default="data/raw/gaming_news_raw.json")
    c.add_argument("--max_per_source", type=int, default=200)
    c.add_argument("--min_words", type=int, default=150)
    c.add_argument("--delay_s", type=float, default=1.0)
    c.add_argument("--timeout_s", type=float, default=12.0)
    c.set_defaults(func=cmd_collect)

    b = sub.add_parser("build")
    b.add_argument("--raw_json", required=True)
    b.add_argument("--out_dir", default="data/processed")
    b.add_argument("--min_words", type=int, default=150)
    b.add_argument("--seed", type=int, default=42)
    b.set_defaults(func=cmd_build)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
