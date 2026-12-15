"""Member 1: streaming Excel -> Parquet. Preserve all raw source columns."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from openpyxl import load_workbook
import pyarrow as pa
import pyarrow.parquet as pq
from .config import YEARS, RAW, PARQUET, REQUIRED, excel_name, parquet_name

def cell_text(value):
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    s = str(value).strip()
    return s if s else None

def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def header_and_rows(sheet):
    rows = sheet.iter_rows(values_only=True)
    headers = [str(x).strip().upper() if x is not None else "" for x in next(rows)]
    while headers and not headers[-1]:
        headers.pop()
    if not headers or "" in headers or len(set(headers)) != len(headers):
        raise ValueError(f"Invalid or repeated column header: {headers}")
    missing = set(REQUIRED) - set(headers)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)}")
    return headers, rows

def convert_one(source, destination, year, batch_size=50_000, expected_headers=None):
    """Write a temporary file and replace only after all rows validate."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    wb = load_workbook(source, read_only=True, data_only=True)
    writer = None
    try:
        # Require exactly one matching data sheet (don't silently pick a non-data tab).
        matching = []
        for ws in wb.worksheets:
            try:
                headers, _ = header_and_rows(ws)
                matching.append(ws.title)
            except (ValueError, StopIteration):
                pass
        if len(matching) != 1:
            raise ValueError(f"{source.name}: expected one data sheet, found {matching}")
        ws = wb[matching[0]]
        headers, rows = header_and_rows(ws)
        if expected_headers is not None and set(headers) != set(expected_headers):
            raise ValueError(f"{source.name}: schema differs from first workbook")
        order = list(expected_headers or headers)
        index = [headers.index(col) for col in order]
        schema = pa.schema([(col, pa.string()) for col in order])
        writer = pq.ParquetWriter(temp, schema, compression="snappy")
        batch, count = [], 0
        for n, row in enumerate(rows, start=2):
            if all(v is None for v in row):
                continue
            if any(v is not None for v in row[len(headers):]):
                raise ValueError(f"{source.name} row {n}: values outside header")
            values = [cell_text(row[i] if i < len(row) else None) for i in index]
            if values[order.index("C_YEAR")] != str(year):
                raise ValueError(f"{source.name} row {n}: C_YEAR does not match filename")
            batch.append(dict(zip(order, values)))
            if len(batch) >= batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                count += len(batch)
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            count += len(batch)
        if count == 0:
            raise ValueError(f"{source.name} contains no records")
        writer.close()
        writer = None
        if pq.ParquetFile(temp).metadata.num_rows != count:
            raise RuntimeError("Parquet row-count validation failed")
        temp.replace(destination)
        return {"year": year, "source": source.name, "row_count": count,
                "columns": len(order), "headers": order, "sheet": ws.title,
                "source_sha256": file_digest(source), "parquet": destination.name,
                "parquet_bytes": destination.stat().st_size}
    finally:
        if writer is not None:
            writer.close()
        wb.close()
        temp.unlink(missing_ok=True)

def convert_all(years=YEARS, raw=RAW, target=PARQUET):
    missing = [excel_name(y) for y in years if not (raw / excel_name(y)).is_file()]
    if missing:
        raise FileNotFoundError(f"Place these files in {raw}: {missing}")
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / "conversion_manifest.json"
    manifest.unlink(missing_ok=True)  # failed re-run must not look complete
    reports, headers = [], None
    for year in years:
        report = convert_one(raw / excel_name(year), target / parquet_name(year), year,
                             expected_headers=headers)
        headers = report["headers"]
        reports.append(report)
        print(f"{year}: {report['row_count']:,} person rows")
    manifest.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
                                   "files": reports}, indent=2), encoding="utf-8")
    return reports

def validate_manifest(directory=PARQUET, years=YEARS):
    manifest = json.loads((directory / "conversion_manifest.json").read_text(encoding="utf-8"))
    if [r["year"] for r in manifest["files"]] != list(years):
        raise ValueError("Conversion manifest does not match the requested years.")
    for row in manifest["files"]:
        p = directory / row["parquet"]
        if not p.is_file() or pq.ParquetFile(p).metadata.num_rows != row["row_count"]:
            raise ValueError(f"Parquet file missing or inconsistent: {p}")
    return manifest
