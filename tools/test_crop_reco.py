import pandas as pd
import joblib
from pathlib import Path
from pyqt_app.app_modern import compute_metrics_from_datasets, get_crop_recommendation

try:
    guj_df = pd.read_excel('data/DATA_SET_WITH_CROP_TYPE.xlsx')
except Exception as e:
    print('Gujarat data load error:', e)
    guj_df = None

cat_model = None
p = Path('models/catboost_crop_model.pkl')
if p.exists():
    try:
        cat_model = joblib.load(p)
    except Exception as e:
        print('CatBoost load error:', e)

regions = ['Gujarat','Maharashtra']
soils = ['Alluvial soil','Black Soil','Clay soil','Red soil']

for region in regions:
    print(f"\nRegion: {region}")
    for soil in soils:
        metrics = compute_metrics_from_datasets(region, soil, guj_df, None)
        crop = get_crop_recommendation(region, metrics, cat_model, guj_df, None)
        print(f"  Soil={soil:13s} -> Crop={crop}")
