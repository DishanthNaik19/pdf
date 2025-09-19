


"""
pdf_to_json.py

Parse a PDF and export a structured JSON preserving pages, sections, paragraphs, tables, and charts (images).

Usage (from Spyder / IPython console):
>>> from pdf_to_json import convert_pdf_to_json
>>> convert_pdf_to_json("sample.pdf", "sample_output.json")

Or from command line:
python pdf_to_json.py -i sample.pdf -o sample_output.json

Notes:
- Uses pdfplumber for text/tables, PyMuPDF (fitz) for images, pytesseract for OCR fallback.
- Optional: camelot for improved table extraction (requires Ghostscript + opencv).
"""

import os
import io
import json
import argparse
import logging
import statistics
import re

# External libs
try:
    import pdfplumber
except Exception as e:
    raise ImportError("pdfplumber is required. pip install pdfplumber") from e

try:
    import fitz  # PyMuPDF
except Exception as e:
    raise ImportError("pymupdf (fitz) is required. pip install pymupdf") from e

from PIL import Image
import pandas as pd

# Optional OCR
try:
    import pytesseract
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False

# Optional table lib
try:
    import camelot
    _HAS_CAMELOT = True
except Exception:
    _HAS_CAMELOT = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def extract_images_with_fitz(pdf_path, images_dir):
    """
    Extract images from the PDF using PyMuPDF (fitz).
    Returns dict: {page_number: [image_path, ...], ...}
    """
    images_by_page = {}
    doc = fitz.open(pdf_path)
    ensure_dir(images_dir)
    for pno in range(len(doc)):
        page_num = pno + 1
        page = doc[pno]
        image_list = page.get_images(full=True)
        images_by_page[page_num] = []
        for idx, img in enumerate(image_list, start=1):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.n >= 5:  # CMYK: convert to RGB first
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                img_bytes = pix.tobytes("png")
                img_name = f"page{page_num}_img{idx}.png"
                img_path = os.path.join(images_dir, img_name)
                with open(img_path, "wb") as f:
                    f.write(img_bytes)
                images_by_page[page_num].append(img_path)
                pix = None
            except Exception as ex:
                logging.warning(f"Failed to extract image on page {page_num} idx {idx}: {ex}")
    return images_by_page


def group_chars_to_lines(chars, y_tol=3):
    """
    Group pdfplumber page.chars (character dicts) into text lines using vertical proximity.
    Returns a list of {'text':..., 'top':..., 'mean_size': ...}
    """
    if not chars:
        return []

    # Sort by top, then x0
    sorted_chars = sorted(chars, key=lambda c: (round(c.get("top", 0), 1), c.get("x0", 0)))
    lines = []
    for ch in sorted_chars:
        if not lines:
            lines.append({"top": ch["top"], "chars": [ch]})
            continue
        # if close to last line's top, append
        if abs(ch["top"] - lines[-1]["top"]) <= y_tol:
            lines[-1]["chars"].append(ch)
            # update running average top
            lines[-1]["top"] = sum(cc["top"] for cc in lines[-1]["chars"]) / len(lines[-1]["chars"])
        else:
            lines.append({"top": ch["top"], "chars": [ch]})

    # Build line text and size
    result = []
    for ln in lines:
        chars_sorted = sorted(ln["chars"], key=lambda c: c.get("x0", 0))
        text = "".join(c.get("text", "") for c in chars_sorted).strip()
        sizes = [c.get("size", 0) for c in chars_sorted if c.get("size", None) is not None]
        mean_size = statistics.mean(sizes) if sizes else 0
        # clean whitespace
        text = re.sub(r'\s+', ' ', text)
        if text:
            result.append({"text": text, "top": ln["top"], "mean_size": mean_size})
    return result


def detect_heading_lines(lines):
    """
    Heuristics to flag which lines are headings.
    Returns a list of booleans aligned with lines input.
    """
    if not lines:
        return []

    sizes = [max(0.1, l["mean_size"]) for l in lines]
    median_size = statistics.median(sizes)
    # threshold heuristics
    threshold = max(median_size + 1.2, median_size * 1.15)

    # unique sizes sorted desc to derive levels
    uniq_sizes = sorted({round(s, 2) for s in sizes}, reverse=True)
    def size_level(s):
        for idx, us in enumerate(uniq_sizes):
            if abs(round(s,2) - us) < 0.4:
                return idx + 1
        return len(uniq_sizes)

    headings = []
    for ln in lines:
        text = ln["text"]
        s = ln["mean_size"]
        # uppercase ratio
        alpha_chars = [c for c in text if c.isalpha()]
        upper_ratio = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0
        is_numbered = bool(re.match(r'^\d+(\.\d+)*\s+', text))
        ends_colon = text.strip().endswith(":")
        is_short = len(text) < 150

        is_heading = (s >= threshold) or (upper_ratio > 0.65 and is_short) or is_numbered or ends_colon
        headings.append({"is_heading": is_heading, "level": size_level(s) if is_heading else None})
    return headings


def extract_tables_from_page(page, page_number):
    """
    Try pdfplumber table detection. Returns list of {'bbox': (top,bottom), 'data':rows}
    """
    result = []
    try:
        tables = page.find_tables()  # returns Table objects
    except Exception:
        tables = []
    for t in tables:
        try:
            data = t.extract()
            bbox = t.bbox  # (x0, top, x1, bottom)
            result.append({"bbox": (bbox[1], bbox[3]), "data": data})
        except Exception:
            # fallback to page.extract_table() if find_tables fails
            try:
                data = page.extract_table()
                if data:
                    # no bbox available
                    result.append({"bbox": None, "data": data})
            except Exception:
                pass
    # As an alternative: pdfplumber page.extract_tables()
    if not result:
        try:
            raw_tables = page.extract_tables()
            for tbl in raw_tables:
                if tbl:
                    result.append({"bbox": None, "data": tbl})
        except Exception:
            pass
    return result


def ocr_page_via_fitz(pdf_path, page_number, dpi=200):
    """
    Render page via PyMuPDF and OCR using pytesseract; return text
    """
    if not _HAS_TESSERACT:
        return ""
    doc = fitz.open(pdf_path)
    pno = page_number - 1
    page = doc[pno]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    from PIL import Image
    im = Image.open(io.BytesIO(img_bytes))
    text = pytesseract.image_to_string(im)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def convert_pdf_to_json(pdf_path, output_json=None, images_dir="output/images", use_camelot=False, ocr=True):
    """
    Main function. Produces a JSON with pages -> content[] where content items are paragraphs, tables, charts.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    if not output_json:
        output_json = os.path.join("output", f"{base_name}.json")
    ensure_dir(os.path.dirname(output_json) or ".")

    # extract images
    logging.info("Extracting images with PyMuPDF...")
    images_by_page = extract_images_with_fitz(pdf_path, images_dir)

    pages_out = []

    with pdfplumber.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        logging.info(f"PDF opened, pages: {page_count}")
        for p_index, page in enumerate(pdf.pages, start=1):
            logging.info(f"Processing page {p_index}/{page_count}")
            page_entry = {"page_number": p_index, "content": []}

            # get characters and lines
            lines = group_chars_to_lines(page.chars)
            # get headings detection
            heading_info = detect_heading_lines(lines)

            # tables
            tables = extract_tables_from_page(page, p_index)
            table_bboxes = [tb["bbox"] for tb in tables if tb.get("bbox")]
            # pdfplumber images: we can get positional info for images on page
            pl_images = getattr(page, "images", []) or page.images or []
            # match pdfplumber images with fitz extracted images if possible by sequence
            image_paths = images_by_page.get(p_index, [])

            # Build events (lines, tables, images) with vertical coordinate 'top'
            events = []
            # tables events
            for tb in tables:
                top = tb["bbox"][0] if tb.get("bbox") else None
                events.append({"type": "table", "top": top if top is not None else 1e6, "data": tb["data"]})

            # image events (use pdfplumber positions if available to place them)
            if pl_images:
                for idx, im in enumerate(pl_images, start=0):
                    top = im.get("top", None)
                    path = image_paths[idx] if idx < len(image_paths) else (image_paths[0] if image_paths else None)
                    events.append({"type": "chart", "top": top if top is not None else 1e6 - 1, "image_path": path, "description": None})
            else:
                # fallback: if fitz found images but pdfplumber didn't, place them near top of page (best-effort)
                for idx, path in enumerate(image_paths):
                    events.append({"type": "chart", "top": 1e6 - (idx + 1), "image_path": path, "description": None})

            # line events: but skip lines that fall inside table bbox or image bbox
            def line_in_bbox(line_top, bboxes):
                for (t, b) in bboxes:
                    if t is None or b is None:
                        continue
                    # if line_top between t and b
                    if t - 0.5 <= line_top <= b + 0.5:
                        return True
                return False

            for idx, ln in enumerate(lines):
                # skip if line sits inside a table bbox -> already captured by table extraction
                if table_bboxes and line_in_bbox(ln["top"], table_bboxes):
                    continue
                # we also skip lines that are inside pl_images if provided
                img_bboxes = [(im.get("top", None), im.get("bottom", None)) for im in pl_images] if pl_images else []
                if img_bboxes and line_in_bbox(ln["top"], img_bboxes):
                    continue
                events.append({"type": "line", "top": ln["top"], "text": ln["text"], "mean_size": ln["mean_size"], "line_idx": idx})

            # sort events top->bottom
            events_sorted = sorted(events, key=lambda e: (e["top"] if e["top"] is not None else 1e6))

            # iterate events and create structured content
            current_section = None
            current_sub_section = None
            paragraph_buffer = []

            # helper to flush paragraph buffer
            def flush_paragraph():
                nonlocal paragraph_buffer
                if paragraph_buffer:
                    joined = " ".join(paragraph_buffer).strip()
                    if joined:
                        page_entry["content"].append({
                            "type": "paragraph",
                            "section": current_section,
                            "sub_section": current_sub_section,
                            "text": joined
                        })
                    paragraph_buffer = []

            # map line_idx -> heading_info
            li_map = {i: heading_info[i] for i in range(len(heading_info))} if heading_info else {}

            for ev in events_sorted:
                if ev["type"] == "line":
                    li = ev.get("line_idx", None)
                    hinfo = li_map.get(li, {}) if li is not None else {}
                    if hinfo.get("is_heading"):
                        # flush previous paragraph
                        flush_paragraph()
                        # update section/subsection based on level
                        level = hinfo.get("level", 1)
                        if level == 1:
                            current_section = ev["text"]
                            current_sub_section = None
                        else:
                            # treat as sub-section
                            if current_section is None:
                                current_section = ev["text"] if level == 1 else None
                            else:
                                current_sub_section = ev["text"]
                        # also add the heading itself as a short paragraph (optional)
                        page_entry["content"].append({
                            "type": "paragraph",
                            "section": current_section,
                            "sub_section": current_sub_section,
                            "text": ev["text"]
                        })
                    else:
                        # regular text line -> accumulate
                        paragraph_buffer.append(ev["text"])
                elif ev["type"] == "table":
                    flush_paragraph()
                    page_entry["content"].append({
                        "type": "table",
                        "section": current_section,
                        "description": None,
                        "table_data": ev.get("data", [])
                    })
                elif ev["type"] == "chart":
                    flush_paragraph()
                    page_entry["content"].append({
                        "type": "chart",
                        "section": current_section,
                        "description": ev.get("description"),
                        "image_path": ev.get("image_path")
                    })
                else:
                    # unknown -> ignore
                    pass

            # finished page events
            flush_paragraph()

            # If page had no chars (likely scanned), perform OCR if enabled
            page_text = page.extract_text() or ""
            if (not page_text or page_text.strip() == "") and ocr:
                logging.info(f"Page {p_index} appears empty text-wise. Attempting OCR...")
                ocr_text = ocr_page_via_fitz(pdf_path, p_index) if _HAS_TESSERACT else ""
                if ocr_text:
                    page_entry["content"].append({
                        "type": "paragraph",
                        "section": None,
                        "sub_section": None,
                        "text": ocr_text
                    })

            pages_out.append(page_entry)

            # Optionally: try camelot for higher accuracy table extraction (if enabled)
            if use_camelot and _HAS_CAMELOT:
                try:
                    import camelot
                    cm_tables = camelot.read_pdf(pdf_path, pages=str(p_index), flavor="stream")
                    if cm_tables:
                        for ct in cm_tables:
                            pages_out[-1]["content"].append({
                                "type": "table",
                                "section": None,
                                "description": "Extracted by camelot",
                                "table_data": ct.df.values.tolist()
                            })
                except Exception as ex:
                    logging.warning(f"camelot extraction on page {p_index} failed: {ex}")

    # assemble final JSON
    out = {"pages": pages_out}
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    logging.info(f"Saved JSON -> {output_json}")
    return output_json


# CLI wrapper
def main_cli():
    parser = argparse.ArgumentParser(description="PDF -> structured JSON extractor")
    parser.add_argument("-i", "--input", required=True, help="Input PDF path")
    parser.add_argument("-o", "--output", default=None, help="Output JSON path")
    parser.add_argument("--images_dir", default="output/images", help="Where to save extracted images")
    parser.add_argument("--use_camelot", action="store_true", help="Try camelot for extra table detection (optional)")
    parser.add_argument("--no_ocr", action="store_true", help="Disable OCR fallback")
    args = parser.parse_args()

    convert_pdf_to_json(args.input, args.output, images_dir=args.images_dir, use_camelot=args.use_camelot, ocr=(not args.no_ocr))


if __name__ == "__main__":
    
    # Instead of using argparse CLI, just call the function directly
    input_pdf = r"C:\Users\Dishanth\OneDrive\Desktop\Assignment Task_ PDF Parsing.pdf"
    output_json = r"C:\Users\Dishanth\OneDrive\Desktop\pdf_to_json\output"
import sys
sys.path.append(r"C:\Users\Dishanth\OneDrive\Desktop\pdf_to_json")

from pdf_to_json import convert_pdf_to_json  # if code is in pdf_to_json.py
    # OR if your function is inside this same file, just call it:
convert_pdf_to_json(input_pdf, output_json)

