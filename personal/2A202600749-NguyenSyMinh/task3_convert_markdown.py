"""
Task 3 — Convert toàn bộ file trong data/landing/ thành Markdown.

Sử dụng MarkItDown của Microsoft:
    https://github.com/microsoft/markitdown

Cài đặt:
    pip install markitdown

Hướng dẫn:
    1. Scan toàn bộ file trong data/landing/ (PDF, DOCX, JSON)
    2. Convert sang Markdown
    3. Lưu vào data/standardized/ giữ nguyên cấu trúc thư mục
"""

import json
from pathlib import Path

from markitdown import MarkItDown

LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def convert_legal_docs():
    """Convert PDF/DOCX files trong data/landing/legal/ sang markdown."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    md = MarkItDown()

    for filepath in legal_dir.iterdir():
        if filepath.suffix.lower() in (".pdf", ".docx", ".doc"):
            print(f"Converting: {filepath.name}")
            ext = filepath.suffix.lower()
            text_content = ""
            converted = False

            if ext == ".docx":
                # Try markitdown first for docx
                try:
                    result = md.convert(str(filepath))
                    text_content = result.text_content
                    converted = True
                    print(f"  [OK] Saved: {filepath.stem}.md (via markitdown)")
                except Exception as e:
                    print(f"  [INFO] Markitdown failed for {filepath.name}: {e}. Trying fallback...")

            if not converted:
                try:
                    if ext == ".pdf":
                        from pypdf import PdfReader
                        reader = PdfReader(str(filepath))
                        text_parts = []
                        for page in reader.pages:
                            t = page.extract_text()
                            if t:
                                text_parts.append(t)
                        text_content = "\n\n".join(text_parts)
                        converted = True
                        print(f"  [OK] Saved: {filepath.stem}.md (via pypdf)")
                    elif ext in (".doc", ".docx"):
                        import win32com.client
                        import os
                        abs_path = os.path.abspath(str(filepath))
                        word = win32com.client.Dispatch("Word.Application")
                        word.Visible = False
                        doc = word.Documents.Open(abs_path)
                        text_content = doc.Content.Text.replace("\r", "\n")
                        doc.Close(False)
                        try:
                            word.Quit()
                        except Exception:
                            pass
                        converted = True
                        print(f"  [OK] Saved: {filepath.stem}.md (via Word COM)")
                except Exception as ex:
                    print(f"  [ERROR] Conversion failed for {filepath.name}: {ex}")

            if converted and text_content:
                output_path = output_dir / f"{filepath.stem}.md"
                output_path.write_text(text_content, encoding="utf-8")


def convert_news_articles():
    """Convert JSON crawled articles trong data/landing/news/ sang markdown."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filepath in news_dir.iterdir():
        if filepath.suffix.lower() == ".json":
            print(f"Converting: {filepath.name}")
            data = json.loads(filepath.read_text(encoding="utf-8"))
            output_path = output_dir / f"{filepath.stem}.md"

            # Thêm metadata header
            header = f"# {data.get('title', 'Unknown')}\n\n"
            header += f"**Source:** {data.get('url', 'N/A')}\n"
            header += f"**Crawled:** {data.get('date_crawled', 'N/A')}\n\n---\n\n"

            content = header + data.get("content_markdown", "")
            output_path.write_text(content, encoding="utf-8")
            print(f"  [OK] Saved: {output_path}")


def convert_all():
    """Convert toàn bộ files."""
    print("=" * 50)
    print("Task 3: Convert to Markdown (MarkItDown)")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    convert_legal_docs()

    print("\n--- News Articles ---")
    convert_news_articles()

    print("\n[OK] Done! Output tai:", OUTPUT_DIR)


if __name__ == "__main__":
    convert_all()
