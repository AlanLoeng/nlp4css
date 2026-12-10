"""Render a report README.md (with its relative figure links) to PDF.

Usage: python captions/src/render_pdf.py captions/report/prediction_markets/README.md \
           captions/report/prediction_markets/REPORT.pdf
"""
import os
import sys

from markdown_it import MarkdownIt
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm;
        @bottom-right { content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; } }
body { font-family: "DejaVu Sans", "WenQuanYi Zen Hei", sans-serif; font-size: 9pt; line-height: 1.42; color: #191919; }
h1 { font-size: 15pt; margin: 0 0 6pt; }
h2 { font-size: 12pt; margin: 16pt 0 6pt; border-bottom: 1px solid #ddd; padding-bottom: 2pt; }
h3 { font-size: 10.5pt; margin: 12pt 0 4pt; }
p, li { margin: 3pt 0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.8pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt; font-size: 7.8pt; white-space: pre-wrap; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 7.8pt; width: 100%; }
th, td { border: 1px solid #d0d0d0; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
th { background: #f2f2f2; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt; page-break-inside: avoid; }
p:has(> img) { page-break-inside: avoid; }
a { color: #1a5fb4; text-decoration: none; }
em { color: #444; }
"""


def main(src, dst):
    md = open(src, encoding="utf-8").read()
    # CommonMark + GFM tables, so nested lists render as they do on GitHub
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(md)
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    HTML(string=html, base_url=os.path.dirname(os.path.abspath(src))).write_pdf(dst)
    print(dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
