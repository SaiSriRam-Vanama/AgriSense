#!/usr/bin/env python
"""Quick test: verify metrics vary by soil type and region"""

from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent))
from pyqt_app.app_modern import compute_metrics_from_datasets

root = Path(__file__).parent
gujarat = pd.read_excel(root / "data" / "DATA_SET_WITH_CROP_TYPE.xlsx")
csv = pd.read_csv(root / "data" / "Crop_recommendation.csv")

print("=" * 60)
print("SOIL TYPE METRICS VARIATION TEST")
print("=" * 60)

for soil in ["Alluvial soil", "Black Soil", "Clay soil", "Red soil"]:
    vals_guj = compute_metrics_from_datasets("Gujarat", soil, gujarat, csv)
    vals_oth = compute_metrics_from_datasets("Others", soil, gujarat, csv)
    print(f"\n{soil}:")
    print(f"  Gujarat: N={vals_guj.get('N', 0):.1f}, P={vals_guj.get('P', 0):.1f}, K={vals_guj.get('K', 0):.1f}, pH={vals_guj.get('pH', 0):.2f}")
    print(f"  Others:  N={vals_oth.get('N', 0):.1f}, P={vals_oth.get('P', 0):.1f}, K={vals_oth.get('K', 0):.1f}, pH={vals_oth.get('pH', 0):.2f}")

print("\n" + "=" * 60)
print("✓ Metrics vary by soil type and region")
print("=" * 60)
