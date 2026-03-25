"""Generate top-1 classification stats markdown from sample parquet."""

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# allow importing categories from the same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from categories import CATEGORY_TAXONOMY

INPUT = Path(__file__).resolve().parent / "output" / "sample_10000.parquet"
OUTPUT = INPUT.with_name("sample_10000_stats_02131050.md")


def main():
    df = pd.read_parquet(INPUT)
    total = len(df)

    top1_cats: list[str] = []
    error_count = 0

    for _, row in df.iterrows():
        cats = row["secondary_categories"]
        if cats is None or len(cats) == 0:
            error_count += 1
            continue
        top1_cats.append(cats[0]["category"])

    classified = len(top1_cats)
    counter = Counter(top1_cats)

    # build rows grouped by CATEGORY_TAXONOMY key order
    lines: list[str] = []
    lines.append("# Top-1 Classification Statistics\n")
    lines.append(f"- **Total**: {total}")
    lines.append(f"- **Error / Empty**: {error_count}")
    lines.append(f"- **Classified**: {classified}\n")
    lines.append("| Primary | Secondary | Count | % |")
    lines.append("|---------|-----------|------:|---:|")

    grand_total = 0
    for primary, secondaries in CATEGORY_TAXONOMY.items():
        group: list[tuple[str, int]] = []
        for sec in secondaries:
            key = f"{primary}-{sec}"
            cnt = counter.pop(key, 0)
            if cnt > 0:
                group.append((sec, cnt))
        # also pick up any unexpected secondaries under this primary
        for key in list(counter.keys()):
            if key.startswith(f"{primary}-"):
                sec = key.split("-", 1)[1]
                group.append((sec, counter.pop(key)))

        if not group:
            continue

        group.sort(key=lambda x: -x[1])
        subtotal = sum(c for _, c in group)
        grand_total += subtotal

        first = True
        for sec, cnt in group:
            pct = cnt / classified * 100
            pri_col = f"**{primary}**" if first else ""
            lines.append(f"| {pri_col} | {sec} | {cnt} | {pct:.1f}% |")
            first = False
        sub_pct = subtotal / classified * 100
        lines.append(f"| | **Subtotal** | **{subtotal}** | **{sub_pct:.1f}%** |")

    # any remaining unknown primaries
    if counter:
        for key, cnt in counter.most_common():
            pct = cnt / classified * 100
            lines.append(f"| **Unknown** | {key} | {cnt} | {pct:.1f}% |")
            grand_total += cnt

    total_pct = grand_total / classified * 100
    lines.append(f"| **Total** | | **{grand_total}** | **{total_pct:.1f}%** |")
    lines.append("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Written to {OUTPUT}  ({grand_total} classified / {total} total)")


if __name__ == "__main__":
    main()
