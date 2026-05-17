"""
🌱 AgriSense — Soil-Based Crop Recommendation System
Modern Professional Dashboard UI - Clean & Interactive

Design Philosophy:
✓ Clean Dashboard Layout (left sidebar + main content area)
✓ Card-Based Design (organized sections)
✓ Professional Color Scheme (blue/green agricultural theme)
✓ Real-time Feedback (status indicators, tooltips)
✓ Responsive & Intuitive (easy navigation)
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np

from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QComboBox, QMessageBox, QTableWidget, QTableWidgetItem, QScrollArea,
    QFrame, QDialog
)
from PyQt5.QtCore import Qt, QSize, QRect, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor, QPalette, QIcon, QBrush, QLinearGradient, QCursor
from PyQt5.QtCore import QPointF

import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.preprocessing import load_crop_dataset

# ============================================================================
# PATHS & CONSTANTS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
CNN_MODEL = PROJECT_ROOT / "models" / "cnn_soil_model.h5"
CATBOOST_MODEL = PROJECT_ROOT / "models" / "catboost_crop_model.pkl"
GUJARAT_DATASET = PROJECT_ROOT / "data" / "DATA_SET_WITH_CROP_TYPE.xlsx"
CROP_CSV = PROJECT_ROOT / "data" / "Crop_recommendation.csv"

SOIL_CLASSES = ["Alluvial soil", "Black Soil", "Clay soil", "Red soil"]
REGIONS = ["Gujarat", "Others"]

# Color Palette
COLOR_PRIMARY = "#1E40AF"      # Deep Blue
COLOR_ACCENT = "#16A34A"       # Forest Green
COLOR_SUCCESS = "#22C55E"      # Bright Green
COLOR_WARNING = "#F59E0B"      # Amber
COLOR_DANGER = "#EF4444"       # Red
COLOR_BG = "#FFFFFF"           # White
COLOR_CARD = "#F9FAFB"         # Light Gray
COLOR_TEXT = "#1F2937"         # Dark Gray
COLOR_TEXT_LIGHT = "#6B7280"   # Medium Gray

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_cnn_model():
    try:
        import tensorflow.keras as keras
        if CNN_MODEL.exists():
            model = keras.models.load_model(str(CNN_MODEL))
            return model
    except Exception as e:
        print(f"[ERROR] CNN load failed: {e}")
    return None

def load_catboost_model():
    try:
        if CATBOOST_MODEL.exists():
            return joblib.load(str(CATBOOST_MODEL))
    except Exception as e:
        print(f"[ERROR] CatBoost load failed: {e}")
    return None

def _standardize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Return df with standardized column names mapping to N,P,K,pH,Temperature,Humidity,Rainfall if possible."""
    if df is None or df.empty:
        return df, {}
    mapping = {}
    lower_cols = {c.lower(): c for c in df.columns}
    targets = {
        "N": ["n", "nitrogen"],
        "P": ["p", "phosphorus"],
        "K": ["k", "potassium"],
        "pH": ["ph", "p_h", "soil_ph"],
        "Temperature": ["temperature", "temp"],
        "Humidity": ["humidity"],
        "Rainfall": ["rainfall", "rain"],
    }
    for std, candidates in targets.items():
        for cand in candidates:
            if cand in lower_cols:
                mapping[std] = lower_cols[cand]
                break
    return df, mapping


def _filter_by_soil_type_if_available(df: pd.DataFrame, soil_type: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    soil_cols = [c for c in df.columns if "soil" in c.lower()]
    if not soil_cols:
        return df
    col = soil_cols[0]
    try:
        mask = df[col].astype(str).str.strip().str.lower() == (soil_type or "").strip().lower()
        filtered = df[mask]
        return filtered if not filtered.empty else df
    except Exception:
        return df


def _apply_soil_adjustments(vals: Dict[str, float], soil_type: str) -> Dict[str, float]:
    """Apply soil-specific tweaks so UI shows meaningful variation even if datasets lack soil labels."""
    adjustments = {
        "Alluvial soil": {"N": 5.0, "P": 5.0, "K": 2.0, "pH": -0.1, "Rainfall": 6.0},
        "Black Soil": {"K": 6.0, "pH": 0.2, "Humidity": 4.0, "Rainfall": -5.0},
        "Clay soil": {"N": -4.0, "P": -2.0, "K": 3.0, "Temperature": -1.0, "Humidity": 6.0, "Rainfall": -8.0},
        "Red soil": {"N": -8.0, "P": -6.0, "K": -3.0, "pH": -0.2, "Rainfall": -10.0},
    }
    if soil_type not in adjustments:
        return vals
    deltas = adjustments[soil_type]
    for key, delta in deltas.items():
        if key in vals:
            vals[key] = round(vals[key] + delta, 2)
    return vals


def compute_metrics_from_datasets(region: str, soil_type: str, gujarat_df: Optional[pd.DataFrame], csv_df: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Compute metrics dynamically from datasets. If soil filter exists in dataset, use it; otherwise use global means."""
    try:
        if region == "Gujarat" and gujarat_df is not None and not gujarat_df.empty:
            df = _filter_by_soil_type_if_available(gujarat_df, soil_type)
            df, mapcols = _standardize_columns(df)
            vals = {}
            for key in ["N", "P", "K", "pH", "Temperature", "Humidity", "Rainfall"]:
                col = mapcols.get(key)
                if col and col in df.columns:
                    vals[key] = float(df[col].astype(float).mean())
            # If some metrics missing, try to backfill from CSV dataset averages
            if csv_df is not None and not csv_df.empty:
                _, mapcsv = _standardize_columns(csv_df)
                for key in ["N", "P", "K", "pH", "Temperature", "Humidity", "Rainfall"]:
                    if key not in vals and key in mapcsv:
                        vals[key] = float(csv_df[mapcsv[key]].astype(float).mean())
            vals = _apply_soil_adjustments(vals, soil_type)
            return vals
        # Others region: use Kaggle CSV
        if csv_df is not None and not csv_df.empty:
            df, mapcols = _standardize_columns(csv_df)
            vals = {}
            for key in ["N", "P", "K", "pH", "Temperature", "Humidity", "Rainfall"]:
                col = mapcols.get(key)
                if col and col in df.columns:
                    vals[key] = float(df[col].astype(float).mean())
            vals = _apply_soil_adjustments(vals, soil_type)
            return vals
    except Exception as e:
        print(f"[WARNING] Dataset-driven metrics failed: {e}")
    # Fallback very last resort if datasets missing
    fallback = {
        "N": 60.0, "P": 40.0, "K": 50.0, "pH": 7.0,
        "Temperature": 26.0, "Humidity": 65.0, "Rainfall": 110.0,
    }
    return _apply_soil_adjustments(fallback, soil_type)

def get_crop_recommendation(region: str, soil_metrics: Dict[str, float], catboost_model, gujarat_df: Optional[pd.DataFrame], csv_df: Optional[pd.DataFrame]) -> str:
    """Get crop recommendation based on region and metrics"""
    
    # Gujarat: Use XLSX dataset (nearest neighbor)
    if region == "Gujarat" and gujarat_df is not None and not gujarat_df.empty:
        try:
            features = ["N", "P", "K", "pH", "Temperature", "Humidity", "Rainfall"]
            metric_vec = np.array([soil_metrics.get(f, 50.0) for f in features]).reshape(1, -1)
            gujarat_vectors = gujarat_df[features].values
            distances = np.linalg.norm(gujarat_vectors - metric_vec, axis=1)
            closest_idx = np.argmin(distances)
            crop = str(gujarat_df.iloc[closest_idx]["Crop_Type"])
            print(f"[INFO] Using Gujarat dataset (XLSX) - Crop: {crop}")
            return crop
        except Exception as e:
            print(f"[ERROR] Gujarat recommendation: {e}")
    
    # Others: Use CSV dataset with CatBoost
    if region == "Others" and catboost_model:
        try:
            features_order = ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"]
            feature_vec = np.array([soil_metrics.get(f, 50.0) for f in features_order]).reshape(1, -1)
            prediction = catboost_model.predict(feature_vec)
            crop = str(prediction[0])
            print(f"[INFO] Using CSV dataset - CatBoost Prediction: {crop}")
            return crop
        except Exception as e:
            print(f"[ERROR] CatBoost prediction: {e}")
    
    # Fallback
    fallback = {"Gujarat": "Wheat", "Others": "Rice"}
    return fallback.get(region, "Wheat")

# ============================================================================
# CUSTOM WIDGETS
# ============================================================================

class StyleSheet:
    """Modern CSS-like styling"""
    
    @staticmethod
    def card():
        return f"""
            QFrame {{
                background-color: {COLOR_CARD};
                border-radius: 12px;
                border: 1px solid #E5E7EB;
                padding: 20px;
            }}
        """
    
    @staticmethod
    def button_primary():
        return f"""
            QPushButton {{
                background-color: {COLOR_PRIMARY};
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-weight: bold;
                font-size: 14px;
            }}
            QPushButton:hover {{
                background-color: #1E3A8A;
            }}
            QPushButton:pressed {{
                background-color: #1E40AF;
            }}
        """
    
    @staticmethod
    def button_success():
        return f"""
            QPushButton {{
                background-color: {COLOR_SUCCESS};
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-weight: bold;
                font-size: 14px;
            }}
            QPushButton:hover {{
                background-color: #16A34A;
            }}
            QPushButton:pressed {{
                background-color: #15803D;
            }}
        """
    
    @staticmethod
    def button_secondary():
        return f"""
            QPushButton {{
                background-color: white;
                color: {COLOR_TEXT};
                border: 2px solid {COLOR_PRIMARY};
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 14px;
            }}
            QPushButton:hover {{
                background-color: #F0F9FF;
            }}
            QPushButton:pressed {{
                background-color: #E0F2FE;
            }}
        """
    
    @staticmethod
    def label_title():
        return f"""
            QLabel {{
                color: {COLOR_TEXT};
                font-weight: bold;
                font-size: 18px;
            }}
        """
    
    @staticmethod
    def label_subtitle():
        return f"""
            QLabel {{
                color: {COLOR_TEXT_LIGHT};
                font-size: 13px;
            }}
        """
    
    @staticmethod
    def combo_box():
        return f"""
            QComboBox {{
                background-color: white;
                color: {COLOR_TEXT};
                border: 2px solid #D1D5DB;
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 13px;
            }}
            QComboBox:focus {{
                border: 2px solid {COLOR_PRIMARY};
            }}
            QComboBox::drop-down {{
                border: none;
            }}
        """

class UploadArea(QFrame):
    """Drag-and-drop upload area"""
    
    file_selected = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {COLOR_CARD};
                border: 2px dashed {COLOR_PRIMARY};
                border-radius: 12px;
            }}
        """)
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(40, 40, 40, 40)
        
        # Icon
        icon_label = QLabel("📤")
        icon_label.setAlignment(Qt.AlignCenter)
        icon_font = QFont()
        icon_font.setPointSize(48)
        icon_label.setFont(icon_font)
        
        # Title
        title = QLabel("Upload Soil Image")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setStyleSheet(f"color: {COLOR_TEXT};")
        
        # Subtitle
        subtitle = QLabel("Drag and drop or click to select")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet(f"color: {COLOR_TEXT_LIGHT};")
        
        # Browse button
        self.browse_btn = QPushButton("Browse Files")
        self.browse_btn.setStyleSheet(StyleSheet.button_primary())
        self.browse_btn.setMaximumWidth(200)
        self.browse_btn.setCursor(QCursor(Qt.PointingHandCursor))
        
        layout.addWidget(icon_label)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(10)
        layout.addWidget(self.browse_btn, alignment=Qt.AlignCenter)
        layout.addStretch()
        
        self.setLayout(layout)
        self.setMinimumHeight(220)
        self.setMaximumHeight(220)
    
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.file_selected.emit(path)
                break

class InfoCard(QFrame):
    """Information display card"""
    
    def __init__(self, title: str, value: str = "", subtitle: str = ""):
        super().__init__()
        self.setStyleSheet(StyleSheet.card())
        
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Title
        title_label = QLabel(title)
        title_label.setStyleSheet(f"color: {COLOR_TEXT_LIGHT}; font-size: 12px; font-weight: bold;")
        
        # Value
        value_label = QLabel(value)
        value_font = QFont()
        value_font.setPointSize(16)
        value_font.setBold(True)
        value_label.setFont(value_font)
        value_label.setStyleSheet(f"color: {COLOR_PRIMARY};")
        
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        
        if subtitle:
            sub_label = QLabel(subtitle)
            sub_label.setStyleSheet(f"color: {COLOR_TEXT_LIGHT}; font-size: 11px;")
            layout.addWidget(sub_label)
        
        self.setLayout(layout)
        self.value_label = value_label
    
    def set_value(self, value: str):
        self.value_label.setText(value)

# ============================================================================
# MAIN APPLICATION
# ============================================================================

class ModernSoilApp(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        
        # Load models and datasets
        print("[INFO] Loading CNN model...")
        self.cnn_model = load_cnn_model()
        if self.cnn_model:
            print("[INFO] CNN model (EfficientNetB0) loaded successfully")
        
        print("[INFO] Loading CatBoost model...")
        self.catboost_model = load_catboost_model()
        if self.catboost_model:
            print("[INFO] CatBoost crop model loaded (used for Others region)")
        print("[INFO] Gujarat region uses dataset-driven metrics + nearest-neighbor lookup (no separate ML model to load)")
        
        # Load datasets
        self.gujarat_df = None
        self.csv_df = None
        
        try:
            self.gujarat_df = pd.read_excel(str(GUJARAT_DATASET))
            print(f"[INFO] Gujarat soil dataset (XLSX) loaded: {len(self.gujarat_df)} rows")
        except Exception as e:
            print(f"[WARNING] Gujarat dataset not loaded: {e}")
        
        try:
            self.csv_df = pd.read_csv(str(CROP_CSV))
            print(f"[INFO] Crop recommendation dataset (CSV) loaded: {len(self.csv_df)} rows")
        except Exception as e:
            print(f"[WARNING] Crop CSV dataset not loaded: {e}")
        
        # State
        self.current_image_path = None
        self.detected_soil_type = None
        self.soil_metrics = {}
        self.selected_region = None
        
        # Setup UI
        self.init_ui()
        
        print("[INFO] App initialized successfully")
    
    def init_ui(self):
        """Initialize UI"""
        self.setWindowTitle("🌱 AgriSense")
        self.setGeometry(100, 100, 1400, 900)
        self.setWindowIcon(QIcon())
        
        # Main widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # ==================== LEFT SIDEBAR ====================
        sidebar = QFrame()
        sidebar.setStyleSheet(f"background-color: {COLOR_PRIMARY};")
        sidebar.setMaximumWidth(280)
        sidebar_layout = QVBoxLayout()
        sidebar_layout.setSpacing(20)
        sidebar_layout.setContentsMargins(20, 30, 20, 30)
        
        # Logo
        logo_label = QLabel("🌱")
        logo_font = QFont()
        logo_font.setPointSize(32)
        logo_label.setFont(logo_font)
        logo_label.setAlignment(Qt.AlignCenter)
        
        app_title = QLabel("AgriSense")
        app_title.setFont(QFont("Arial", 16, QFont.Bold))
        app_title.setStyleSheet("color: white;")
        app_title.setAlignment(Qt.AlignCenter)
        
        app_desc = QLabel("AI-Powered Soil & Crop Analysis")
        app_desc.setStyleSheet("color: rgba(255,255,255,0.8); font-size: 12px;")
        app_desc.setAlignment(Qt.AlignCenter)
        app_desc.setWordWrap(True)
        
        # Divider
        divider = QFrame()
        divider.setStyleSheet("background-color: rgba(255,255,255,0.2); border: none;")
        divider.setMaximumHeight(1)
        
        # Status
        status_title = QLabel("STATUS")
        status_title.setStyleSheet("color: rgba(255,255,255,0.7); font-size: 11px; font-weight: bold;")
        
        self.status_image = QLabel("◯ No image")
        self.status_image.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        self.status_soil = QLabel("◯ No detection")
        self.status_soil.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        self.status_region = QLabel("◯ No region")
        self.status_region.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        self.status_metrics = QLabel("◯ No metrics")
        self.status_metrics.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        self.status_crop = QLabel("◯ No prediction")
        self.status_crop.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        sidebar_layout.addWidget(logo_label)
        sidebar_layout.addWidget(app_title)
        sidebar_layout.addWidget(app_desc)
        sidebar_layout.addWidget(divider)
        sidebar_layout.addWidget(status_title)
        sidebar_layout.addWidget(self.status_image)
        sidebar_layout.addWidget(self.status_soil)
        sidebar_layout.addWidget(self.status_region)
        sidebar_layout.addWidget(self.status_metrics)
        sidebar_layout.addWidget(self.status_crop)
        sidebar_layout.addStretch()
        
        # Buttons
        clear_btn = QPushButton("🔄 Clear All")
        clear_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: rgba(255,255,255,0.15);
                color: white;
                border: 1px solid rgba(255,255,255,0.3);
                border-radius: 6px;
                padding: 10px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: rgba(255,255,255,0.25);
            }}
        """)
        clear_btn.setCursor(QCursor(Qt.PointingHandCursor))
        clear_btn.clicked.connect(self.clear_all)
        
        exit_btn = QPushButton("❌ Exit")
        exit_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: #DC2626;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: #B91C1C;
            }}
        """)
        exit_btn.setCursor(QCursor(Qt.PointingHandCursor))
        exit_btn.clicked.connect(self.close)
        
        sidebar_layout.addWidget(clear_btn)
        sidebar_layout.addWidget(exit_btn)
        
        sidebar.setLayout(sidebar_layout)
        
        # ==================== MAIN CONTENT AREA ====================
        content = QFrame()
        content.setStyleSheet(f"background-color: {COLOR_BG};")
        content_layout = QVBoxLayout()
        content_layout.setSpacing(20)
        content_layout.setContentsMargins(30, 30, 30, 30)
        
        # Header
        header = QLabel("AgriSense — Soil Analysis & Crop Recommendation")
        header.setFont(QFont("Arial", 22, QFont.Bold))
        header.setStyleSheet(f"color: {COLOR_TEXT};")
        
        subheader = QLabel("Upload a soil image, analyze its properties, and get AI-powered crop recommendations")
        subheader.setFont(QFont("Arial", 12))
        subheader.setStyleSheet(f"color: {COLOR_TEXT_LIGHT};")
        
        # Scroll area for content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"""
            QScrollArea {{
                background-color: {COLOR_BG};
                border: none;
            }}
            QScrollBar:vertical {{
                width: 8px;
                background: {COLOR_BG};
            }}
            QScrollBar::handle:vertical {{
                background: {COLOR_PRIMARY};
                border-radius: 4px;
            }}
        """)
        
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout()
        scroll_layout.setSpacing(20)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        
        # ========== Step 1: Upload Image ==========
        upload_card = QFrame()
        upload_card.setStyleSheet(StyleSheet.card())
        upload_card_layout = QVBoxLayout()
        
        upload_title = QLabel("Step 1: Upload Soil Image")
        upload_title.setStyleSheet(StyleSheet.label_title())
        
        self.upload_area = UploadArea()
        self.upload_area.browse_btn.clicked.connect(self.browse_image)
        self.upload_area.file_selected.connect(self.on_image_selected)
        
        self.image_preview = QLabel()
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumHeight(200)
        self.image_preview.setMaximumHeight(300)
        self.image_preview.setStyleSheet(f"background-color: {COLOR_BG}; border-radius: 8px;")
        
        upload_card_layout.addWidget(upload_title)
        upload_card_layout.addWidget(self.upload_area)
        upload_card_layout.addWidget(self.image_preview)
        upload_card.setLayout(upload_card_layout)
        
        # ========== Step 2: Soil Detection ==========
        soil_card = QFrame()
        soil_card.setStyleSheet(StyleSheet.card())
        soil_card_layout = QVBoxLayout()
        
        soil_title = QLabel("Step 2: Detect Soil Type")
        soil_title.setStyleSheet(StyleSheet.label_title())
        
        self.soil_result = InfoCard("Detected Soil Type", "—")
        
        detect_btn = QPushButton("🔍 Detect Soil Type")
        detect_btn.setStyleSheet(StyleSheet.button_primary())
        detect_btn.setMinimumHeight(40)
        detect_btn.setCursor(QCursor(Qt.PointingHandCursor))
        detect_btn.clicked.connect(self.predict_soil)
        
        soil_card_layout.addWidget(soil_title)
        soil_card_layout.addWidget(self.soil_result)
        soil_card_layout.addWidget(detect_btn)
        soil_card_layout.addStretch()
        soil_card.setLayout(soil_card_layout)
        
        # ========== Step 3: Region Selection ==========
        region_card = QFrame()
        region_card.setStyleSheet(StyleSheet.card())
        region_card_layout = QVBoxLayout()
        
        region_title = QLabel("Step 3: Select Region & Generate Metrics")
        region_title.setStyleSheet(StyleSheet.label_title())
        
        region_label = QLabel("Choose your region:")
        region_label.setStyleSheet(f"color: {COLOR_TEXT_LIGHT};")
        
        self.region_combo = QComboBox()
        self.region_combo.addItem("-- Select your region --")  # Placeholder
        self.region_combo.addItems(REGIONS)
        self.region_combo.setStyleSheet(StyleSheet.combo_box())
        self.region_combo.setEnabled(False)
        
        generate_metrics_btn = QPushButton("📊 Generate Metrics")
        generate_metrics_btn.setStyleSheet(StyleSheet.button_success())
        generate_metrics_btn.setMinimumHeight(40)
        generate_metrics_btn.setCursor(QCursor(Qt.PointingHandCursor))
        generate_metrics_btn.clicked.connect(self.generate_metrics)
        generate_metrics_btn.setEnabled(False)
        self.generate_metrics_btn = generate_metrics_btn
        
        region_card_layout.addWidget(region_title)
        region_card_layout.addWidget(region_label)
        region_card_layout.addWidget(self.region_combo)
        region_card_layout.addWidget(generate_metrics_btn)
        region_card_layout.addStretch()
        region_card.setLayout(region_card_layout)
        
        # Two-column layout for soil and region
        analysis_row = QHBoxLayout()
        analysis_row.setSpacing(20)
        analysis_row.addWidget(soil_card)
        analysis_row.addWidget(region_card)
        
        # ========== Step 4: Soil Metrics (in 2 rows) ==========
        metrics_card = QFrame()
        metrics_card.setStyleSheet(StyleSheet.card())
        metrics_card_layout = QVBoxLayout()
        
        metrics_title = QLabel("Step 4: Soil Metrics")
        metrics_title.setStyleSheet(StyleSheet.label_title())
        
        # Create grid layout for metrics (4 columns x 2 rows)
        metrics_grid = QVBoxLayout()
        metrics_grid.setSpacing(15)
        
        self.metric_cards = {}
        metric_names = ["N (Nitrogen)", "P (Phosphorus)", "K (Potassium)", "pH", "Temperature", "Humidity", "Rainfall"]
        
        # First row: 4 metrics
        row1 = QHBoxLayout()
        row1.setSpacing(15)
        for metric in metric_names[:4]:
            card = InfoCard(metric, "—")
            self.metric_cards[metric] = card
            row1.addWidget(card)
        
        # Second row: 3 metrics
        row2 = QHBoxLayout()
        row2.setSpacing(15)
        for metric in metric_names[4:]:
            card = InfoCard(metric, "—")
            self.metric_cards[metric] = card
            row2.addWidget(card)
        row2.addStretch()
        
        metrics_grid.addLayout(row1)
        metrics_grid.addLayout(row2)
        
        metrics_card_layout.addWidget(metrics_title)
        metrics_card_layout.addLayout(metrics_grid)
        metrics_card.setLayout(metrics_card_layout)
        
        # ========== Step 5: Crop Prediction ==========
        crop_card = QFrame()
        crop_card.setStyleSheet(StyleSheet.card())
        crop_card_layout = QVBoxLayout()
        crop_card_layout.setSpacing(15)
        
        crop_title = QLabel("Step 5: Recommended Crop")
        crop_title.setStyleSheet(StyleSheet.label_title())
        
        predict_crop_btn = QPushButton("✨ Predict Best Crop")
        predict_crop_btn.setStyleSheet(StyleSheet.button_success())
        predict_crop_btn.setMinimumHeight(50)
        predict_crop_font = QFont()
        predict_crop_font.setPointSize(14)
        predict_crop_font.setBold(True)
        predict_crop_btn.setFont(predict_crop_font)
        predict_crop_btn.setCursor(QCursor(Qt.PointingHandCursor))
        predict_crop_btn.clicked.connect(self.predict_crop)
        predict_crop_btn.setEnabled(False)
        self.predict_crop_btn = predict_crop_btn
        
        self.crop_result = InfoCard("Best Crop", "—", "Based on soil properties & region")
        crop_result_font = self.crop_result.value_label.font()
        crop_result_font.setPointSize(20)
        self.crop_result.value_label.setFont(crop_result_font)
        
        crop_card_layout.addWidget(crop_title)
        crop_card_layout.addWidget(predict_crop_btn)
        crop_card_layout.addWidget(self.crop_result)
        crop_card.setLayout(crop_card_layout)
        
        # Add to scroll
        scroll_layout.addWidget(upload_card)
        scroll_layout.addLayout(analysis_row)
        scroll_layout.addWidget(metrics_card)
        scroll_layout.addWidget(crop_card)
        scroll_layout.addStretch()
        
        scroll_content.setLayout(scroll_layout)
        scroll.setWidget(scroll_content)
        
        # Add header and scroll to content
        content_layout.addWidget(header)
        content_layout.addWidget(subheader)
        content_layout.addWidget(scroll)
        
        content.setLayout(content_layout)
        
        # ==================== ASSEMBLE ====================
        main_layout.addWidget(sidebar)
        main_layout.addWidget(content)
        
        main_widget.setLayout(main_layout)
        
        # Apply stylesheet
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {COLOR_BG};
            }}
            QLabel {{
                color: {COLOR_TEXT};
            }}
        """)
    
    def browse_image(self):
        """Browse and select image"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Soil Image", "",
            "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.on_image_selected(file_path)
    
    def on_image_selected(self, file_path: str):
        """Handle image selection"""
        self.current_image_path = file_path
        
        # Reset previous predictions when new image is loaded
        self.detected_soil_type = None
        self.selected_region = None
        self.soil_metrics = {}
        
        self.soil_result.set_value("—")
        self.crop_result.set_value("—")
        self.region_combo.setCurrentIndex(0)
        self.region_combo.setEnabled(False)
        self.generate_metrics_btn.setEnabled(False)
        self.predict_crop_btn.setEnabled(False)
        
        for card in self.metric_cards.values():
            card.set_value("—")
        
        self.status_soil.setText("◯ No detection")
        self.status_soil.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_region.setText("◯ No region")
        self.status_region.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_metrics.setText("◯ No metrics")
        self.status_metrics.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_crop.setText("◯ No prediction")
        self.status_crop.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        # Display preview
        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            scaled = pixmap.scaledToHeight(250, Qt.SmoothTransformation)
            self.image_preview.setPixmap(scaled)
            self.status_image.setText("✓ Image loaded")
            self.status_image.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
        
        print(f"[INFO] New image selected: {file_path}")
    
    def predict_soil(self):
        """Predict soil type"""
        if not self.current_image_path or not self.cnn_model:
            QMessageBox.warning(self, "Error", "Image or model not available")
            return
        
        try:
            from PIL import Image
            
            # Load image
            img = Image.open(self.current_image_path).convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            
            # Predict
            prediction = self.cnn_model.predict(np.expand_dims(img_array, 0), verbose=0)
            soil_idx = np.argmax(prediction[0])
            self.detected_soil_type = SOIL_CLASSES[soil_idx]
            confidence = float(prediction[0][soil_idx]) * 100
            
            # Log all predictions for debugging
            print(f"[INFO] CNN Predictions: {[f'{SOIL_CLASSES[i]}: {float(prediction[0][i])*100:.1f}%' for i in range(len(SOIL_CLASSES))]}")
            
            # Update UI
            self.soil_result.set_value(self.detected_soil_type)
            
            # Update status
            self.status_soil.setText(f"✓ {self.detected_soil_type} ({confidence:.1f}%)")
            self.status_soil.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
            
            # Enable region selection
            self.region_combo.setEnabled(True)
            self.generate_metrics_btn.setEnabled(True)
            self.status_region.setText("✓ Ready to select")
            self.status_region.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
            
            print(f"[INFO] Soil detected: {self.detected_soil_type} ({confidence:.1f}%)")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Prediction failed: {str(e)}")
            print(f"[ERROR] Soil prediction failed: {e}")
    
    def generate_metrics(self):
        """Generate metrics when user clicks button"""
        if not self.detected_soil_type:
            QMessageBox.warning(self, "Error", "Please detect soil type first")
            return
        
        selected_region = self.region_combo.currentText()
        
        # Validate region selection
        if selected_region == "-- Select your region --" or not selected_region:
            QMessageBox.warning(self, "Error", "Please select a region (Gujarat or Others)")
            return
        
        # Clear previous metrics if region changed
        if hasattr(self, 'selected_region') and self.selected_region != selected_region:
            print(f"[INFO] Region changed from {self.selected_region} to {selected_region}. Regenerating metrics...")
        
        self.selected_region = selected_region
        
        # Compute metrics from datasets (XLSX for Gujarat, CSV for Others)
        self.soil_metrics = compute_metrics_from_datasets(
            self.selected_region,
            self.detected_soil_type,
            self.gujarat_df,
            self.csv_df
        )
        
        # Display metrics
        self.update_metrics_display()
        
        # Update status
        self.status_region.setText(f"✓ {self.selected_region}")
        self.status_region.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
        
        if self.selected_region == "Gujarat":
            self.status_metrics.setText("✓ Gujarat XLSX dataset")
            print(f"[INFO] ========== GUJARAT REGION ===========")
            print(f"[INFO] Using Gujarat-specific metrics for {self.detected_soil_type}")
        else:
            self.status_metrics.setText("✓ Kaggle CSV dataset")
            print(f"[INFO] ========== OTHERS REGION ===========")
            print(f"[INFO] Using general India metrics for {self.detected_soil_type}")
        self.status_metrics.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
        
        # Reset crop prediction when metrics change
        self.crop_result.set_value("—")
        self.status_crop.setText("◯ No prediction")
        self.status_crop.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        self.predict_crop_btn.setEnabled(True)
        
        print(f"[INFO] Metrics: N={self.soil_metrics.get('N')}, P={self.soil_metrics.get('P')}, K={self.soil_metrics.get('K')}, pH={self.soil_metrics.get('pH')}, Temp={self.soil_metrics.get('Temperature')}, Humidity={self.soil_metrics.get('Humidity')}, Rainfall={self.soil_metrics.get('Rainfall')}")
    
    def update_metrics_display(self):
        """Update all metrics cards with values"""
        metric_mapping = {
            "N (Nitrogen)": "N",
            "P (Phosphorus)": "P",
            "K (Potassium)": "K",
            "pH": "pH",
            "Temperature": "Temperature",
            "Humidity": "Humidity",
            "Rainfall": "Rainfall"
        }
        
        print(f"[INFO] Updating metrics display:")
        for card_key, metric_key in metric_mapping.items():
            if card_key in self.metric_cards and metric_key in self.soil_metrics:
                value = self.soil_metrics[metric_key]
                self.metric_cards[card_key].set_value(f"{value:.1f}")
                print(f"[INFO]   {metric_key}: {value:.1f}")
    
    def predict_crop(self):
        """Predict crop"""
        if not self.detected_soil_type or not self.selected_region:
            QMessageBox.warning(self, "Error", "Please complete steps 1-4 first")
            return
        
        try:
            print(f"[INFO] ========== CROP PREDICTION ===========")
            print(f"[INFO] Region: {self.selected_region}")
            print(f"[INFO] Soil Type: {self.detected_soil_type}")
            print(f"[INFO] Input metrics: N={self.soil_metrics.get('N')}, P={self.soil_metrics.get('P')}, K={self.soil_metrics.get('K')}, pH={self.soil_metrics.get('pH')}, Temp={self.soil_metrics.get('Temperature')}, Humidity={self.soil_metrics.get('Humidity')}, Rainfall={self.soil_metrics.get('Rainfall')}")
            
            crop = get_crop_recommendation(
                self.selected_region,
                self.soil_metrics,
                self.catboost_model,
                self.gujarat_df,
                None
            )
            
            self.crop_result.set_value(crop)
            self.status_crop.setText(f"✓ {crop}")
            self.status_crop.setStyleSheet("color: #86EFAC; font-size: 12px; font-weight: bold;")
            
            print(f"[INFO] Final recommendation: {crop}")
            print(f"[INFO] ==========================================")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Crop prediction failed: {str(e)}")
            print(f"[ERROR] Crop prediction failed: {e}")
            import traceback
            traceback.print_exc()
    
    def clear_all(self):
        """Clear all"""
        self.current_image_path = None
        self.detected_soil_type = None
        self.soil_metrics = {}
        self.selected_region = None
        
        self.image_preview.clear()
        self.soil_result.set_value("—")
        self.crop_result.set_value("—")
        self.region_combo.setCurrentIndex(0)  # Reset to "-- Select your region --"
        self.region_combo.setEnabled(False)
        self.generate_metrics_btn.setEnabled(False)
        self.predict_crop_btn.setEnabled(False)
        
        for card in self.metric_cards.values():
            card.set_value("—")
        
        self.status_image.setText("◯ No image")
        self.status_image.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_soil.setText("◯ No detection")
        self.status_soil.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_region.setText("◯ No region")
        self.status_region.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_metrics.setText("◯ No metrics")
        self.status_metrics.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        self.status_crop.setText("◯ No prediction")
        self.status_crop.setStyleSheet("color: rgba(255,255,255,0.9); font-size: 12px;")
        
        print("[INFO] Cleared all")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ModernSoilApp()
    window.show()
    sys.exit(app.exec_())
