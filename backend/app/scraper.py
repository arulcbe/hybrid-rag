import os
import re
from typing import List
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_SOURCE_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"


def _clean_text(text: str) -> str:
    """Collapse extra whitespace and newlines into clean single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def fetch_html(url: str, timeout: int = 20) -> str:
    """Fetch raw HTML from the live TNAU Agritech page."""
    # Strip URL fragment (#cs) before sending HTTP request
    base_url = url.split("#")[0]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(base_url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.text


def parse_tnau_schemes(html: str, source_url: str) -> List[Document]:
    """
    Parse TNAU Paddy Schemes HTML into structured LangChain Documents.
    Captures both:
    1) Category index summaries (e.g., State Level Schemes / Central Schemes lists)
    2) Individual scheme detail tables (benefits, eligibility, officer)
    """
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer"]):
        tag.decompose()

    raw_docs: List[Document] = []
    current_section = "Tamil Nadu Paddy Schemes"

    # --- 1. Capture category index lists (State Level / Central Schemes etc.) ---
    current_category = None
    category_items: dict[str, List[str]] = {}
    category_keywords = ["state level", "state scheme", "central scheme", "centrally sponsored"]

    for tag in soup.find_all(["h1", "h2", "h3", "h4", "strong", "b", "p", "li", "a"]):
        txt = _clean_text(tag.get_text(" ", strip=True))
        if not txt or len(txt) < 4:
            continue

        txt_lower = txt.lower()
        if any(kw in txt_lower for kw in category_keywords) and len(txt) < 80:
            current_category = txt
            category_items.setdefault(current_category, [])
            continue

        # Collect scheme names listed under the active category
        if current_category and tag.name in ["a", "li"] and 10 <= len(txt) <= 120:
            if txt not in category_items[current_category]:
                category_items[current_category].append(txt)

    for cat_name, items in category_items.items():
        if items:
            summary_text = f"Category: {cat_name}\nList of schemes under {cat_name}:\n" + "\n".join(
                f"- {item}" for item in items
            )
            raw_docs.append(
                Document(
                    page_content=summary_text,
                    metadata={
                        "source": source_url,
                        "section": cat_name,
                        "type": "category_index",
                    },
                )
            )

    # --- 2. Extract structured scheme detail tables (skip outer wrapper tables) ---
    tables = [t for t in soup.find_all("table") if not t.find("table")]

    for t_idx, table in enumerate(tables):
        rows = table.find_all("tr")
        if not rows:
            continue

        headers: List[str] = []
        for r_idx, row in enumerate(rows):
            cells = [_clean_text(c.get_text(" ", strip=True)) for c in row.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if not cells:
                continue

            if len(cells) == 1 and len(cells[0]) < 140:
                current_section = cells[0]
                continue

            if not headers and r_idx == 0 and any(
                kw in " ".join(cells).lower()
                for kw in ["scheme", "component", "benefit", "eligibility", "officer", "sl.no", "subsidy"]
            ):
                headers = cells
                continue

            if headers and len(headers) == len(cells):
                row_text = "\n".join(f"{h}: {v}" for h, v in zip(headers, cells))
            else:
                row_text = " | ".join(cells)

            if len(row_text) < 50 or row_text.lower() == current_section.lower():
                continue

            content = f"Section: {current_section}\n{row_text}"
            raw_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": source_url,
                        "section": current_section,
                        "type": "table_row",
                        "table_index": t_idx,
                    },
                )
            )

    # --- 3. Capture any remaining non-table text ---
    text_blocks: List[str] = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if tag.find_parent("table") is not None:
            continue
        txt = _clean_text(tag.get_text(" ", strip=True))
        if len(txt) >= 30:
            text_blocks.append(txt)

    if text_blocks:
        raw_docs.append(
            Document(
                page_content="\n".join(text_blocks),
                metadata={
                    "source": source_url,
                    "section": "Overview & Notes",
                    "type": "text_block",
                },
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(raw_docs)

    """
    Parse TNAU Paddy Schemes HTML into structured LangChain Documents.
    Skips outer layout tables and empty header-only rows.
    """
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer"]):
        tag.decompose()

    raw_docs: List[Document] = []
    current_section = "Tamil Nadu Paddy Schemes"

    # Only process tables that do NOT contain nested tables (avoids empty wrapper rows)
    tables = [t for t in soup.find_all("table") if not t.find("table")]

    for t_idx, table in enumerate(tables):
        rows = table.find_all("tr")
        if not rows:
            continue

        headers: List[str] = []
        for r_idx, row in enumerate(rows):
            cells = [_clean_text(c.get_text(" ", strip=True)) for c in row.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if not cells:
                continue

            # Single-cell row = section heading
            if len(cells) == 1 and len(cells[0]) < 140:
                current_section = cells[0]
                continue

            # Detect column header row
            if not headers and r_idx == 0 and any(
                kw in " ".join(cells).lower()
                for kw in ["scheme", "component", "benefit", "eligibility", "officer", "sl.no", "subsidy"]
            ):
                headers = cells
                continue

            # Build readable row text
            if headers and len(headers) == len(cells):
                row_text = "\n".join(f"{h}: {v}" for h, v in zip(headers, cells))
            else:
                row_text = " | ".join(cells)

            # Skip short/header-only rows that carry no real scheme content
            if len(row_text) < 50 or row_text.lower() == current_section.lower():
                continue

            content = f"Section: {current_section}\n{row_text}"
            raw_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": source_url,
                        "section": current_section,
                        "type": "table_row",
                        "table_index": t_idx,
                    },
                )
            )

    # Also capture any non-table headings, paragraphs, and list items
    text_blocks: List[str] = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if tag.find_parent("table") is not None:
            continue
        txt = _clean_text(tag.get_text(" ", strip=True))
        if len(txt) >= 30:
            text_blocks.append(txt)

    if text_blocks:
        raw_docs.append(
            Document(
                page_content="\n".join(text_blocks),
                metadata={
                    "source": source_url,
                    "section": "Overview & Notes",
                    "type": "text_block",
                },
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(raw_docs)



def scrape_schemes(url: str | None = None) -> List[Document]:
    """End-to-end helper: fetch live HTML and return chunked LangChain Documents."""
    target_url = url or os.getenv("SOURCE_URL", DEFAULT_SOURCE_URL)
    html = fetch_html(target_url)
    docs = parse_tnau_schemes(html, target_url)
    return docs
