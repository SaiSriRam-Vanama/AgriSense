import os
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

try:
	import tensorflow as tf
	from tensorflow.keras.preprocessing import image as keras_image
	from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
except Exception:
	tf = None
	keras_image = None
	mobilenet_preprocess = None
except Exception:
	tf = None
	keras_image = None
	mobilenet_preprocess = None


# Canonical soil types expected from CNN
SOIL_TYPES: List[str] = ["Alluvial soil", "Black Soil", "Clay soil", "Red soil"]


def load_soil_image(file_path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
	"""
	Load and preprocess a soil image for MobileNetV2.

	Returns a 4D tensor (1, H, W, C) suitable for model.predict.
	"""
	if keras_image is None:
		raise RuntimeError("TensorFlow/Keras not available in this environment.")
	img = keras_image.load_img(file_path, target_size=target_size)
	x = keras_image.img_to_array(img)
	x = np.expand_dims(x, axis=0)
	x = mobilenet_preprocess(x)
	return x


def get_soil_metrics(soil_type: str, region: str = "Global", gujart_lab_csv: str = None) -> Dict[str, float]:
	"""
	Automatically fetch N, P, K, pH for a soil type.

	If `region` is "Gujarat" and `gujart_lab_csv` exists, use its values.
	Otherwise, fall back to rule-of-thumb midpoints per soil type.
	"""
	# If Gujarat lab dataset is provided and exists, return the first row as exemplar metrics
	if region.lower() in ("gujarat", "gujart") and gujart_lab_csv and os.path.exists(gujart_lab_csv):
		# Support both Excel and CSV formats
		df = pd.read_excel(gujart_lab_csv) if gujart_lab_csv.endswith('.xlsx') else pd.read_csv(gujart_lab_csv)
		cols = [c for c in df.columns]
		# Expect columns like N,P,K,pH (case-insensitive)
		def col(name):
			for c in cols:
				if c.lower() == name:
					return c
			return None
		ncol, pcol, kcol, phcol = col("n"), col("p"), col("k"), col("ph")
		if not all([ncol, pcol, kcol, phcol]):
			# Fallback to rules if CSV missing expected cols
			return _soil_rules_fallback(soil_type)
		row = df.iloc[0]
		return {
			"N": float(row[ncol]),
			"P": float(row[pcol]),
			"K": float(row[kcol]),
			"pH": float(row[phcol]),
		}

	# Fallback to rule-based typical midpoints
	return _soil_rules_fallback(soil_type)


def _soil_rules_fallback(soil_type: str) -> Dict[str, float]:
	soil_type_key = (soil_type or "").strip().lower()
	rules = {
		"alluvial soil": {"N": 65.0, "P": 40.0, "K": 50.0, "pH": 7.0},
		"black soil": {"N": 45.0, "P": 30.0, "K": 65.0, "pH": 7.6},
		"clay soil": {"N": 55.0, "P": 35.0, "K": 75.0, "pH": 7.3},
		"red soil": {"N": 35.0, "P": 25.0, "K": 45.0, "pH": 6.3},
	}
	# Default neutral values
	default_vals = {"N": 50.0, "P": 30.0, "K": 50.0, "pH": 7.0}
	return rules.get(soil_type_key, default_vals)


def interpret_levels(metrics: Dict[str, float]) -> Dict[str, str]:
	"""
	Convert metrics into Low/Medium/High interpretation using simple thresholds.
	Thresholds are heuristic and can be refined with real lab data.
	"""
	def band(v: float, low: float, high: float) -> str:
		if v < low:
			return "Low"
		if v > high:
			return "High"
		return "Medium"

	N = metrics.get("N", 50.0)
	P = metrics.get("P", 30.0)
	K = metrics.get("K", 50.0)
	pH = metrics.get("pH", 7.0)

	return {
		"N": band(N, 40, 70),
		"P": band(P, 20, 50),
		"K": band(K, 40, 80),
		"pH": band(pH, 6.0, 7.8),
	}


def load_crop_dataset(csv_path: str) -> pd.DataFrame:
	df = pd.read_csv(csv_path)
	# Normalize column names for consistency
	df.columns = [c.strip() for c in df.columns]
	return df


# Gujarat crop list for filtering suitability
GUJARAT_CROPS: List[str] = [
	"groundnut", "cotton", "castor", "bajra", "pearl millet", "wheat",
	"rice", "sorghum", "maize", "sesame", "cumin", "gram", "tur",
	"soybean", "onion", "potato"
]


def compute_crop_feature_means(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Compute per-crop mean feature vector used for nearest-crop selection.
	Expects columns: N,P,K,pH,temperature,humidity,rainfall and label column (e.g., 'label' or 'crop').
	"""
	label_col = None
	for c in df.columns:
		if c.lower() in ("label", "crop"):
			label_col = c
			break
	if not label_col:
		raise ValueError("Dataset must contain a 'label' or 'crop' column.")

	feature_cols = []
	for name in ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]:
		for c in df.columns:
			if c.lower() == name.lower():
				feature_cols.append(c)
				break
	if len(feature_cols) < 7:
		raise ValueError("Dataset missing required feature columns for comparison.")

	means = df.groupby(label_col)[feature_cols].mean().reset_index()
	means.rename(columns={label_col: "crop"}, inplace=True)
	return means


def filter_for_gujarat(predicted_crop: str, crop_means: pd.DataFrame) -> Tuple[str, Dict[str, str]]:
	"""
	If predicted crop is not primary in Gujarat, choose nearest Gujarat crop
	by Euclidean distance in feature space from crop_means.

	Returns (final_crop, info) where info carries a small explanation.
	"""
	crop = (predicted_crop or "").strip().lower()
	if crop in [c.lower() for c in GUJARAT_CROPS]:
		return predicted_crop, {"reason": "Predicted crop is suitable for Gujarat."}

	# Find nearest suitable Gujarat crop
	features = [c for c in crop_means.columns if c != "crop"]
	cm = crop_means.copy()
	cm["crop_lower"] = cm["crop"].str.lower()
	if crop not in cm["crop_lower"].values:
		# Unknown crop in means; default to a popular Gujarat crop
		return "groundnut", {"reason": "Predicted crop not found; defaulting to Gujarat staple."}

	# Vector for predicted crop
	pred_vec = cm.loc[cm["crop_lower"] == crop, features].values.astype(float)
	if pred_vec.size == 0:
		return "groundnut", {"reason": "No features for predicted crop; defaulting."}
	pred_vec = pred_vec.reshape(1, -1)

	# Subset to Gujarat crops
	guj_mask = cm["crop_lower"].isin([c.lower() for c in GUJARAT_CROPS])
	guj = cm.loc[guj_mask].copy()
	if guj.empty:
		return "groundnut", {"reason": "No Gujarat crops in dataset; defaulting."}

	X = guj[features].values.astype(float)
	# Euclidean distances
	dists = np.linalg.norm(X - pred_vec, axis=1)
	idx = int(np.argmin(dists))
	final_crop = guj.iloc[idx]["crop"]
	return str(final_crop), {"reason": "Nearest suitable Gujarat crop selected.", "distance": float(dists[idx])}

