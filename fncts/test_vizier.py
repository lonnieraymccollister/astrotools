from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u
import traceback

# Coordinates from your actual FITS photometry
ra = 188.55039475
dec = 11.77808464

coord = SkyCoord(
    ra=ra * u.deg,
    dec=dec * u.deg,
    frame="icrs"
)

print("Testing VizieR Gaia DR3")
print(f"RA:  {ra}")
print(f"DEC: {dec}")

try:
    viz = Vizier(
        columns=["**", "+_r"],
        row_limit=100
    )

    # Diagnostic radius, not the final matching radius
    result = viz.query_region(
        coord,
        radius=60 * u.arcsec,
        catalog="I/355/gaiadr3",
        cache=False
    )

    print("\nQuery completed.")
    print("Result type:", type(result))
    print("Result representation:", repr(result))

    if result is None:
        print(
            "VizieR returned None. "
            "No catalog table was available for processing."
        )

    elif len(result) == 0:
        print("VizieR returned an empty TableList.")

    else:
        print("Tables returned:", len(result))

        table = result[0]

        print("Number of stars:", len(table))
        print("Available columns:", table.colnames)

        print("\nFirst five stars:")
        print(table[:5])

    if len(result) == 0:
        print("NO RESULTS RETURNED")
    else:
        table = result[0]

        print("Number of stars:", len(table))
        print("Available columns:")
        print(table.colnames)

        print("\nFirst five stars:")
        print(table[:5])

except Exception:
    print("\nVIZIER QUERY FAILED")
    traceback.print_exc()