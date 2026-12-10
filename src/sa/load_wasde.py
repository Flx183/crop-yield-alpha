"""South America Gate 0, Q1: WASDE vintages for Brazil and Argentina (and the US row), as first published.

Source: USDA ESMIS (esmis.nal.usda.gov), which keeps every WASDE release as published (pdf/txt/xls/xml).
Why not USDA's "historical WASDE data" CSVs: usda.gov refuses automated downloads (HTTP 403). ESMIS holds
the reports themselves, so the numbers are the same ones the market saw on release day.

Steps (each saves its output, so a rerun only downloads what is missing):
  list_releases()   walk the ESMIS release list -> data/raw/sa/wasde_releases.csv (date, file links)
  download()        one file per release (txt preferred) -> data/raw/sa/wasde/
  parse_all()       World Corn / World Soybean tables -> data/raw/sa/wasde_vintages.csv

Run from the repo root:  .venv/bin/python -m src.sa.load_wasde [list|download|parse]  (no arg = all)
"""
import os
import re
import sys
import time

import pandas as pd
import requests

BASE = "https://esmis.nal.usda.gov"
LIST_URL = BASE + "/publication/world-agricultural-supply-and-demand-estimates"
FIRST_DATE = "2010-01-01"
RAW_DIR = "data/raw/sa/wasde"
RELEASES_FILE = "data/raw/sa/wasde_releases.csv"
VINTAGES_FILE = "data/raw/sa/wasde_vintages.csv"
PAUSE = 0.5   # seconds between requests, to be polite to the server


def list_page(page):
    """Rows (date, file urls) of one page of the ESMIS release list (10 releases a page, newest first)."""
    html = requests.get(LIST_URL, params={"page": page}, timeout=60).text
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        date = re.search(r'datetime="(\d{4}-\d{2}-\d{2})', row)
        if date:
            files = re.findall(r'href="(/sites/default/release-files/[^"]+)"', row)
            rows.append({"date": date.group(1), "files": " ".join(BASE + f for f in files)})
    return rows


def list_releases():
    """All releases from FIRST_DATE on. The list repeats the newest release at the end of each page."""
    rows, page = [], 0
    while True:
        new = list_page(page)
        rows += new
        if not new or min(r["date"] for r in new) < FIRST_DATE:
            break
        page += 1
        time.sleep(PAUSE)
    table = pd.DataFrame(rows).drop_duplicates().sort_values("date")
    table = table[table["date"] >= FIRST_DATE].reset_index(drop=True)
    os.makedirs(os.path.dirname(RELEASES_FILE), exist_ok=True)
    table.to_csv(RELEASES_FILE, index=False)
    print(f"{len(table)} releases {table['date'].min()} .. {table['date'].max()} -> {RELEASES_FILE}")
    return table


def pick_file(files):
    """One file per release: text if there is one (txt, or asc = old text), else the Excel file."""
    files = str(files).split()
    for ext in ("txt", "asc", "xls"):
        for url in files:
            if url.endswith("." + ext):
                return url
    return None


def local_name(i, row):
    """Row number + date + extension: some dates have several entries (reissues), so keep them apart."""
    url = pick_file(row["files"])
    return os.path.join(RAW_DIR, f"{i:03d}_{row['date']}.{url.rsplit('.', 1)[-1]}") if url else None


def download():
    releases = pd.read_csv(RELEASES_FILE)
    os.makedirs(RAW_DIR, exist_ok=True)
    for i, row in releases.iterrows():
        path = local_name(i, row)
        if path is None:
            print("no txt/xls:", row["date"])
            continue
        if not os.path.exists(path):
            response = requests.get(pick_file(row["files"]), timeout=120)
            response.raise_for_status()
            with open(path, "wb") as f:
                f.write(response.content)
            time.sleep(PAUSE)
    print(f"{len(os.listdir(RAW_DIR))} files in {RAW_DIR}")


# ---------------------------------------------------------------- parsing
TABLES = {"World Corn Supply and Use": "corn", "World Soybean Supply and Use": "soy"}
COUNTRIES = ["Argentina", "Brazil", "United States"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FULL_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
N_COLUMNS = 7   # beginning stocks, production, imports, 2 domestic use columns, exports, ending stocks


def text_rows(path):
    """The file as rows of cell strings. Text: split each line on 2+ spaces. Excel: one row = one sheet row
    (empty cells dropped). Both give rows like ['Brazil', '37.88', ...] or ['Nov', '37.88', ...]."""
    rows = []
    if path.endswith(".xls"):
        import xlrd   # only needed for the 2010-2016 Excel files
        for sheet in xlrd.open_workbook(path).sheets():
            for r in range(sheet.nrows):
                cells = [str(c.value).strip() for c in sheet.row(r) if str(c.value).strip() != ""]
                if cells:
                    rows.append(cells)
    else:
        with open(path, encoding="latin-1") as f:
            for line in f:
                if not re.search(r"WASDE\s*-\s*\d", line):
                    line = line.replace(":", "  ")   # 2010 text tables use ':' as column separators
                cells = []
                for c in re.split(r"\s{2,}", line.strip()):
                    # wide numbers can be one space apart ("313.91 1234.96"): split all-number cells
                    parts = c.split(" ")
                    cells += parts if all(NUMBER.match(p) for p in parts) else [c]
                cells = [c for c in cells if c]
                if cells:
                    rows.append(cells)
    return rows


def clean_cell(cell):
    """Old reports write 'March' and '2009/10 (Projected)': map to 'Mar' and '2009/10 Proj.'."""
    if cell in FULL_MONTHS:
        return cell[:3]
    return cell.replace("(Estimated)", "Est.").replace("(Projected)", "Proj.")


def report_header(rows):
    """(WASDE number, report month 'YYYY-MM'): the most common 'WASDE - nnn' and the most common cell that
    is only a date ('November 2026', or in 2010 'April 9, 2010'). Every page carries both; the most common
    one ignores other dates in the narrative text (the Excel files start with a text sheet)."""
    numbers, months = [], []
    date_cell = re.compile(r"^(" + "|".join(FULL_MONTHS) + r")\s+(?:\d{1,2},\s*)?(\d{4})$")
    for cells in rows:
        found = re.search(r"WASDE\s*-\s*(\d{3})", " ".join(cells))
        if found:
            numbers.append(int(found.group(1)))
        for cell in cells:
            found = date_cell.match(cell)
            if found:
                months.append(f"{found.group(2)}-{FULL_MONTHS.index(found.group(1)) + 1:02d}")
    mode = lambda values: max(set(values), key=values.count) if values else None
    return mode(numbers), mode(months)


def parse_file(path):
    """Production and ending stocks of Argentina, Brazil and the US in the World Corn and World Soybean
    tables: one row per (crop, country, marketing year). The projection year shows monthly rows (last
    month, this month): the row tagged with the report's own month is this release's number, the other
    is kept as a check. In May the new projection year has only the May row."""
    rows = [[clean_cell(c) for c in cells] for cells in text_rows(path)]
    number, month = report_header(rows)
    this_tag = MONTHS[int(month[5:]) - 1] if month else None
    out, crop, year, kind, pending = [], None, None, None, None
    for cells in rows:
        line = " ".join(cells)
        if "Supply and Use" in line:   # a table title: ours, or another table that ends ours
            crop = next((c for title, c in TABLES.items() if title in line), None)
            year, pending = None, None
            continue
        if crop is None:
            continue
        found = re.match(r"^(\d{4}/\d{2})\s*(Est\.|Proj\.)?", cells[0])
        if found:
            year, kind, pending = found.group(1), found.group(2) or "", None
            continue
        numbers = [float(c) for c in cells if NUMBER.match(c)]
        label = cells[0]
        tag = next((c for c in cells[:2] if c in MONTHS), None)
        if label not in MONTHS:   # a region label: ours or another one
            name = re.sub(r"\s+\d/$", "", label).strip()
            pending = name if name in COUNTRIES else None
            if pending is None or year is None:
                continue
            if tag is None:   # a single row with this release's numbers
                if len(numbers) == N_COLUMNS:
                    out.append(record(number, month, crop, pending, year, kind, numbers))
                continue
        if pending is None or year is None or len(numbers) != N_COLUMNS:
            continue
        # A month row of the pending country: fill the record of (crop, country, year), made on first sight
        last = out[-1] if out else None
        if not (last and last["country"] == pending and last["my"] == year and last["crop"] == crop):
            last = record(number, month, crop, pending, year, kind, None)
            out.append(last)
        if tag == this_tag:
            last["production"], last["ending_stocks"] = numbers[1], numbers[-1]
        else:
            last["prev_tag"] = tag
            last["prev_production_in_report"], last["prev_ending_in_report"] = numbers[1], numbers[-1]
    return out


def record(number, month, crop, country, year, kind, numbers):
    """One output row; the 'last month' columns are filled later for the projection year."""
    return {"wasde_no": number, "report_month": month, "crop": crop, "country": country, "my": year,
            "my_type": kind,
            "production": numbers[1] if numbers else None,
            "ending_stocks": numbers[-1] if numbers else None,
            "prev_tag": None, "prev_production_in_report": None, "prev_ending_in_report": None}


def parse_all():
    """Parse every downloaded release; keep the first release of each WASDE number (reissues dropped)."""
    releases = pd.read_csv(RELEASES_FILE)
    rows = []
    for i, row in releases.iterrows():
        path = local_name(i, row)
        if path is None or not os.path.exists(path):
            continue
        for r in parse_file(path):
            rows.append({"release_date": row["date"], "file": os.path.basename(path), **r})
    table = pd.DataFrame(rows)
    table.to_csv(VINTAGES_FILE.replace(".csv", "_all.csv"), index=False)
    print(f"{len(table)} rows from {table['file'].nunique()} files -> {VINTAGES_FILE.replace('.csv', '_all.csv')}")
    return table


def build_vintages(table):
    """First print of each WASDE number (reissues dropped: Dec 2018, Nov 2019 x3; identical numbers),
    then revision = this release minus the previous release that showed the same marketing year."""
    first = table.sort_values(["release_date", "file"]).drop_duplicates(["wasde_no", "crop", "country", "my"])
    first = first.sort_values(["crop", "country", "my", "release_date"]).reset_index(drop=True)
    by = first.groupby(["crop", "country", "my"])
    first["prev_release_date"] = by["release_date"].shift()
    first["prev_production"] = by["production"].shift()
    first["prev_ending_stocks"] = by["ending_stocks"].shift()
    # round: the numbers have 2 decimals, so differences like 0.30000000000001 become 0.3
    first["revision"] = (first["production"] - first["prev_production"]).round(4)
    first["revision_pct"] = 100 * first["revision"] / first["prev_production"]
    first["ending_revision"] = (first["ending_stocks"] - first["prev_ending_stocks"]).round(4)
    columns = ["release_date", "wasde_no", "report_month", "crop", "country", "my", "my_type", "production",
               "ending_stocks", "prev_release_date", "prev_production", "revision", "revision_pct",
               "prev_ending_stocks", "ending_revision", "prev_tag", "prev_production_in_report",
               "prev_ending_in_report"]
    first = first[columns].sort_values(["release_date", "crop", "country", "my"])
    first.to_csv(VINTAGES_FILE, index=False, float_format="%.6g")
    print(f"{len(first)} rows, {first['wasde_no'].nunique()} releases -> {VINTAGES_FILE}")
    return first


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("parse", "all"):
        build_vintages(parse_all())
    if step in ("list", "all"):
        list_releases()
    if step in ("download", "all"):
        download()
