"""
Task 2 — Crawl bài báo về nghệ sĩ liên quan tới ma tuý.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài báo từ các trang tin tức Việt Nam.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).

Cài đặt:
    pip install crawl4ai
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"


def setup_directory():
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


ARTICLE_URLS = [
    "https://vnexpress.net/dien-vien-huu-tin-bi-khoi-to-4477380.html",
    "https://vnexpress.net/ca-si-chi-dan-bi-tam-giu-vi-nghi-lien-quan-ma-tuy-4814349.html",
    "https://vnexpress.net/nguoi-mau-andrea-aybar-bi-tam-giu-4814341.html",
    "https://vnexpress.net/ca-si-chu-bin-bi-tam-giu-vi-to-chuc-su-dung-ma-tuy-4754707.html",
    "https://vnexpress.net/khoi-to-ca-si-chi-dan-nguoi-mau-an-tay-4815849.html",
]


async def crawl_article(url: str) -> dict:
    """
    Crawl một bài báo và trả về dict chứa metadata + content.

    Returns:
        {
            "url": str,
            "title": str,
            "date_crawled": str (ISO format),
            "content_markdown": str
        }
    """
    try:
        from crawl4ai import AsyncWebCrawler
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url)
            if result and result.markdown:
                title = "Unknown Title"
                if hasattr(result, "metadata") and result.metadata:
                    title = result.metadata.get("title", "Unknown Title")
                # If we get a generic title or empty, try extracting it from markdown
                if (title == "Unknown Title" or not title) and result.markdown.startswith("# "):
                    title = result.markdown.split("\n")[0].replace("# ", "").strip()
                
                return {
                    "url": url,
                    "title": title,
                    "date_crawled": datetime.now().isoformat(),
                    "content_markdown": result.markdown,
                }
    except Exception as e:
        print(f"  [WARNING] Crawl4AI failed: {e}. Falling back to requests & bs4...")

    import requests
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.encoding = "utf-8"
    soup = BeautifulSoup(response.text, "html.parser")

    title = ""
    title_tag = soup.find("h1") or soup.find("title")
    if title_tag:
        title = title_tag.get_text().strip()
    if not title:
        title = "Tin tuc nghe si lien quan den ma tuy"

    paragraphs = []
    detail = soup.find(class_="fck_detail")
    if detail:
        paragraphs = [p.get_text().strip() for p in detail.find_all("p") if p.get_text().strip()]
    else:
        paragraphs = [p.get_text().strip() for p in soup.find_all("p") if p.get_text().strip()]

    content = "\n\n".join(paragraphs)

    return {
        "url": url,
        "title": title,
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": f"# {title}\n\n{content}",
    }


async def crawl_all():
    """Crawl toàn bộ bài báo trong ARTICLE_URLS."""
    setup_directory()

    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        article = await crawl_article(url)

        # Lưu file JSON
        filename = f"article_{i:02d}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [OK] Saved: {filepath}")


if __name__ == "__main__":
    if not ARTICLE_URLS:
        print("⚠ Hãy điền ARTICLE_URLS trước khi chạy!")
        print("Gợi ý: tìm bài báo trên VnExpress, Tuổi Trẻ, Thanh Niên, ...")
    else:
        asyncio.run(crawl_all())
