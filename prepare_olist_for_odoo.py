#!/usr/bin/env python3
"""Prepare Olist's real Marketing Funnel dataset for a small Odoo CRM pilot.

Source: https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist
Olist data license: CC BY-NC-SA 4.0. Attribute Olist in project materials.

Usage:
  python prepare_olist_for_odoo.py --input-dir . --sample-size 300

Required files in input dir:
  olist_marketing_qualified_leads_dataset.csv
  olist_closed_deals_dataset.csv

No real names, phone numbers, or email addresses are invented.
A lead without a recorded closed deal is NOT automatically labeled lost.
"""
import argparse
import csv
import random
from pathlib import Path

MQL_FILENAME = "olist_marketing_qualified_leads_dataset.csv"
CLOSED_FILENAME = "olist_closed_deals_dataset.csv"
SRC = "Olist Marketing Funnel (2017-2018)"


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=".", help="Folder containing the two original Olist CSV files")
    parser.add_argument("--output-dir", default=".", help="Folder for prepared CSV outputs")
    parser.add_argument("--sample-size", type=int, default=300, help="Number of records in Odoo pilot import")
    parser.add_argument("--seed", type=int, default=430, help="Reproducible sampling seed")
    args = parser.parse_args()

    src = Path(args.input_dir)
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    mqls = read_csv(src / MQL_FILENAME)
    closed = read_csv(src / CLOSED_FILENAME)

    needed_mql = {"mql_id", "first_contact_date", "landing_page_id", "origin"}
    needed_closed = {"mql_id", "won_date"}
    if not mqls or not needed_mql <= mqls[0].keys():
        raise ValueError(f"Unexpected columns in {MQL_FILENAME}")
    if not closed or not needed_closed <= closed[0].keys():
        raise ValueError(f"Unexpected columns in {CLOSED_FILENAME}")

    lead_ids = [r["mql_id"].strip() for r in mqls]
    if not all(lead_ids) or len(lead_ids) != len(set(lead_ids)):
        raise ValueError("Missing or duplicate mql_id in lead data")

    closed_by_id = {}
    for r in closed:
        mid = r["mql_id"].strip()
        if mid in closed_by_id:
            raise ValueError(f"Duplicate mql_id in closed deals: {mid}")
        if mid and r["won_date"].strip():
            closed_by_id[mid] = r
    if not set(closed_by_id).issubset(set(lead_ids)):
        raise ValueError("Some closed deals do not match MQL records; inspect source files")

    # These four original MQL fields are known at or near first contact.
    # Outcome/closed deal fields are retained for later analysis but must
    # NOT be used as prediction-time input features (target leakage).
    analysis_rows = []
    for r in mqls:
        mid = r["mql_id"].strip()
        won = closed_by_id.get(mid, {})
        analysis_rows.append({
            "mql_id": mid,
            "first_contact_date": r["first_contact_date"],
            "landing_page_id": r["landing_page_id"],
            "origin": r["origin"],
            "recorded_closed_won": int(bool(won)),
            "won_date": won.get("won_date", ""),
            "seller_id": won.get("seller_id", ""),
            "sdr_id": won.get("sdr_id", ""),
            "sr_id": won.get("sr_id", ""),
            "business_segment": won.get("business_segment", ""),
            "lead_type": won.get("lead_type", ""),
        })

    analysis_rows.sort(key=lambda r: (r["first_contact_date"], r["mql_id"]))
    analysis_cols = list(analysis_rows[0].keys())
    write_csv(dest / "olist_analytics_all_leads.csv", analysis_rows, analysis_cols)

    if not 1 <= args.sample_size <= len(analysis_rows):
        raise ValueError(f"sample-size must be between 1 and {len(analysis_rows)}")
    sample = random.Random(args.seed).sample(analysis_rows, args.sample_size)
    sample.sort(key=lambda r: (r["first_contact_date"], r["mql_id"]))

    import_rows = []
    for r in sample:
        import_rows.append({
            "Name": f"Olist seller inquiry | MQL {r['mql_id']}",
            "Description": (
                f"Real anonymized historical record from {SRC}.\n"
                f"MQL ID: {r['mql_id']}\n"
                f"First contact date: {r['first_contact_date']}\n"
                f"Lead origin: {r['origin'] or 'not recorded'}\n"
                f"Landing page ID: {r['landing_page_id']}\n"
                "No actual customer name or contact information is available."
            ),
        })
    write_csv(dest / "odoo_import_olist_pilot.csv", import_rows, ["Name", "Description"])
    write_csv(dest / "odoo_pilot_outcomes_reference.csv", sample, analysis_cols)

    won_n = sum(r["recorded_closed_won"] for r in analysis_rows)
    pilot_won = sum(r["recorded_closed_won"] for r in sample)
    print(f"Total real MQL records: {len(analysis_rows):,}")
    print(f"Matched recorded closed deals: {won_n:,}")
    print(f"Recorded conversion share: {won_n / len(analysis_rows):.2%}")
    print(f"Pilot import: {len(sample):,} leads, of which {pilot_won} have recorded closed deals")
    print("Created: olist_analytics_all_leads.csv")
    print("Created: odoo_import_olist_pilot.csv (map Name and Description in Odoo)")
    print("Created: odoo_pilot_outcomes_reference.csv (NOT for direct CRM import)")
    print("Warning: missing closed deal != verified lost deal. No monetary values invented.")


if __name__ == "__main__":
    main()
