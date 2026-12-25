"""Date the work inside Mathematica notebooks from the edit times their cells record.

A notebook is plain text. Each cell records the times at which it was changed, as seconds since
1 January 1900 (``CellChangeTimes``). The earliest and latest of these date the work inside a notebook
independently of the file's own date, which is only the date it was last saved or copied. Notebooks
written before the front end recorded cell times carry none, and for those the file date is all there
is: an upper bound on the age of the content.

For every notebook in the folders given (not their subfolders) the script records the file date, the
size, the number of input cells, the first and last edit dates and the number of edits in each year. No
kernel is needed and nothing is evaluated.

The folders are arguments because the author's archive of notebooks is kept outside this repository.
The record is written beside this script, in survey_notebook_dates.json, with each folder given relative
to the home directory.

Run: python scripts/survey_notebook_dates.py <folder> [<folder> ...]
"""

import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

EPOCH = datetime(1900, 1, 1)
STAMP = re.compile(r"(3\.\d{3,})\*\^9")
# Seconds since 1900 that fall between mid 2001 and late 2029: anything else is not a cell time.
EARLIEST, LATEST = 3.2e9, 4.1e9


def survey(path: Path) -> dict[str, Any]:
    """File date, size and the span of the cell edit times of one notebook."""
    raw = path.read_text(errors="replace")
    seconds = sorted(s for s in (float(m) * 1e9 for m in STAMP.findall(raw)) if EARLIEST < s < LATEST)
    days = [EPOCH + timedelta(seconds=s) for s in seconds]
    years = Counter(day.year for day in days)
    return {
        "notebook": path.name,
        "file_date": datetime.fromtimestamp(path.stat().st_mtime).date().isoformat(),
        "size_kb": path.stat().st_size // 1024,
        "input_cells": raw.count('"Input"'),
        "first_edit": days[0].date().isoformat() if days else None,
        "last_edit": days[-1].date().isoformat() if days else None,
        "edits_by_year": {str(year): count for year, count in sorted(years.items())},
    }


def relative_to_home(folder: Path) -> str:
    """The folder as a path from the home directory, where it lies inside it."""
    resolved = folder.expanduser().resolve()
    try:
        return "~/" + resolved.relative_to(Path.home()).as_posix()
    except ValueError:
        return resolved.as_posix()


def main() -> None:
    """Survey every folder named on the command line and store the record beside this script."""
    if len(sys.argv) < 2:
        raise SystemExit(
            "No folder given. Name at least one folder of notebooks, for example:\n"
            "  python scripts/survey_notebook_dates.py ~/Documents/Notebooks/GreensTensorCalculations"
        )
    folders = []
    for argument in sys.argv[1:]:
        folder = Path(argument).expanduser()
        if not folder.is_dir():
            raise SystemExit(f"Not a folder: {argument}. Give the path of a folder that holds .nb files.")
        notebooks = [survey(p) for p in sorted(folder.glob("*.nb"), key=lambda p: p.stat().st_mtime)]
        folders.append({"folder": relative_to_home(folder), "notebooks": notebooks})
        dated = sum(1 for n in notebooks if n["first_edit"])
        print(f"{relative_to_home(folder)}: {len(notebooks)} notebooks, {dated} with cell times")
    record = {
        "description": "File dates and cell edit times of Mathematica notebooks",
        "note": "A file date is the date of last saving; cell times date the edits themselves.",
        "folders": folders,
    }
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
