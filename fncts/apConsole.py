#!/usr/bin/env python3
"""Gaia DR4 positional lookup with fixed legacy CSV output columns.
Usage: python apConsole_DR4.py photometry.csv -o gaia_matches.csv --radius 3
Requires: pip install requests astropy
"""
import numpy as np
import argparse
import csv
import io
import math
import sys
import time
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import requests
from astropy.io.votable import parse_single_table

COLUMNS = ["input_ra", "input_dec", "cat_ra", "cat_dec", "sep_arcsec",
           "Gmag", "BPmag", "RPmag", "parallax", "parallax_error", "ruwe"]
SERVERS = [
    ("ESA DR4", "https://gea.esac.esa.int/tap-server/tap/sync"),
    ("AIP DR4", "https://gaia.aip.de/tap/sync"),
]


def find_coordinate(row, names):
    for name in names:
        if name in row and str(row[name]).strip():
            return float(row[name])
    raise ValueError("Missing coordinate: " + "/".join(names))


def query_adql(ra, dec, radius_arcsec):

    radius_degrees = radius_arcsec / 3600.0

    return f"""
    SELECT
        ra,
        dec,
        phot_g_mean_mag,
        phot_bp_mean_mag,
        phot_rp_mean_mag,
        parallax,
        parallax_error,
        ruwe

    FROM gaiadr4.gaia_source

    WHERE DISTANCE(
        {ra:.12f},
        {dec:.12f},
        ra,
        dec
    ) < {radius_degrees:.12f}
    """


def parse_votable(content):
    table = parse_single_table(io.BytesIO(content)).to_table(use_names_over_ids=True)
    return table


def match_one(session, ra, dec, radius, disabled, timeout, retries, pause):
    query = query_adql(ra, dec, radius)
    errors = []
    # Stop querying when every DR4 server is disabled.
    if all(url in disabled for _, url in SERVERS):
        raise RuntimeError(
            "All Gaia DR4 catalog services are disabled. "
            "Cannot continue catalog matching."
        )
    for label, url in SERVERS:
        if url in disabled:
            continue
        for attempt in range(retries + 1):
            try:
                r = session.post(url, data={"REQUEST": "doQuery", "LANG": "ADQL",
                                            "FORMAT": "votable", "QUERY": query},
                                 timeout=timeout)
                if r.status_code == 503:
                    disabled.add(url)
                    print(f"{label}: HTTP 503; skipping for the remainder of this run", file=sys.stderr)
                    errors.append(f"{label}: HTTP 503")
                    break
                if r.status_code == 400:

                    print(
                        "ESA/AIP TAP rejected the query:",
                        file=sys.stderr
                    )

                    print(
                        r.text[:2000],
                        file=sys.stderr
                    )
                r.raise_for_status()
                table = parse_votable(r.content)
                if len(table) == 0:
                    return "NO_MATCH", None, label

                from astropy.coordinates import SkyCoord
                import astropy.units as u

                target = SkyCoord(
                    ra=ra * u.deg,
                    dec=dec * u.deg
                )

                candidates = SkyCoord(
                    ra=table["ra"],
                    dec=table["dec"],
                    unit=(u.deg, u.deg),
                    frame="icrs"
                )

                separations = target.separation(candidates)

                nearest_index = separations.argmin()

                return "MATCH", table[nearest_index], label
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                if attempt < retries:
                    time.sleep(pause)
        # After other errors, try next service.
    return "QUERY_FAIL", "; ".join(errors), None

def main():
    parser = argparse.ArgumentParser(
        description="Gaia DR4 nearest-star lookup: preserve original 11 output columns"
    )

    parser.add_argument(
        "input_csv",
        help="Input photometry CSV file"
    )

    parser.add_argument(
        "-o", "--output",
        default="gaia_dr4_matches.csv"
    )

    parser.add_argument(
        "--radius",
        type=float,
        default=3.0,
        help="Match radius in arcseconds (default: 3)"
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=40.0
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=0
    )

    parser.add_argument(
        "--sleep",
        type=float,
        default=2.0
    )

    args = parser.parse_args()

    if not 0 < args.radius <= 3600 or args.timeout <= 0 or args.max_retries < 0 or args.sleep < 0:
        parser.error("Invalid radius, timeout, retry count or sleep value")

    path = Path(args.input_csv)

    if Path(args.output).resolve() == path.resolve():
        parser.error("Output must not overwrite input")

    disabled = set()

    counts = {
        "MATCH": 0,
        "NO_MATCH": 0,
        "QUERY_FAIL": 0,
        "INVALID_INPUT": 0
    }

    # Gaia DR4 connection retry configuration
    session = requests.Session()

    retry_strategy = Retry(
        total=6,
        connect=6,
        read=6,
        status=6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["POST"]),
        backoff_factor=5.0,
        respect_retry_after_header=True,
        raise_on_status=False
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    print(
        "Gaia DR4 automatic retries enabled.",
        file=sys.stderr
    )

    with path.open("r", newline="", encoding="utf-8-sig") as inp, \
         open(args.output, "w", newline="", encoding="utf-8") as out:

        reader = csv.DictReader(inp)

        if not reader.fieldnames:
            parser.error("Input CSV has no header")

        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        out.flush()

        for index, row in enumerate(reader, 1):

            record = dict.fromkeys(COLUMNS, "")

            try:
                ra = find_coordinate(
                    row, ("ra_deg", "input_ra", "ra")
                )
                dec = find_coordinate(
                    row, ("dec_deg", "input_dec", "dec")
                )

                if not (0 <= ra < 360 and -90 <= dec <= 90):
                    raise ValueError("RA/Dec out of range")
                record["input_ra"] = str(ra)
                record["input_dec"] = str(dec)
            except (ValueError, TypeError) as exc:
                counts["INVALID_INPUT"] += 1
                for c in COLUMNS[2:]:
                    record[c] = "ERR"
                print(f"Row {index}: INVALID_INPUT: {exc}", file=sys.stderr)
                writer.writerow(record)
                # Ensure completed results are written to disk
                out.flush()

                # Pace requests to reduce repeated server load
                time.sleep(args.sleep)
                continue
            status, result, source = match_one(session, ra, dec, args.radius, disabled,
                                                args.timeout, args.max_retries, args.sleep)
            counts[status] += 1
            if status == "MATCH":
                mappings = {"cat_ra": "ra", "cat_dec": "dec", "Gmag": "phot_g_mean_mag",
                            "BPmag": "phot_bp_mean_mag", "RPmag": "phot_rp_mean_mag",
                            "parallax": "parallax", "parallax_error": "parallax_error", "ruwe": "ruwe"}
                for out_name, cat_name in mappings.items():
                    record[out_name] = safe_value(result[cat_name])
                try:
                    cat_ra = float(result["ra"])
                    cat_dec = float(result["dec"])
                    sin_d = math.sin(math.radians((cat_dec - dec) / 2)) ** 2
                    sin_r = math.sin(math.radians((cat_ra - ra) / 2)) ** 2
                    h = min(1.0, sin_d + math.cos(math.radians(dec)) * math.cos(math.radians(cat_dec)) * sin_r)
                    record["sep_arcsec"] = str(math.degrees(2 * math.asin(math.sqrt(max(0.0, h)))) * 3600)
                except (ValueError, TypeError):
                    record["sep_arcsec"] = ""
            elif status == "QUERY_FAIL":
                for c in COLUMNS[2:]:
                    record[c] = "ERR"
                print(f"Row {index}: QUERY_FAIL: {result}", file=sys.stderr)
            writer.writerow(record)
            if index == 1 or index % 25 == 0:
                print(f"Processed {index}: {counts}; latest service: {source}", file=sys.stderr)
    print(f"Done. {counts}. Output: {args.output}")
    print("Catalog: Gaia DR4; endpoints: ESA, Gaia@AIP; matching epoch: DR4 catalog positions")

def safe_value(value):
    """
    Safely convert Gaia catalog values for CSV output.
    """

    if value is None:
        return ""

    # Check for masked Gaia measurements
    if np.ma.is_masked(value):
        return ""

    try:
        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            return ""

    except (TypeError, ValueError):
        return ""

    return str(value)


if __name__ == "__main__":
    main()
