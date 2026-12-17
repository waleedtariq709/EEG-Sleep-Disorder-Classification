#!/usr/bin/env python3
"""
================================================================================
OPTIMIZED GPU-ACCELERATED 1D CNN + MF-DFA HYBRID MODEL
FOR SLEEP DISORDER CLASSIFICATION
================================================================================

Features:
- Modular, clean architecture with proper OOP design
- Comprehensive error handling and logging
- GPU-accelerated MF-DFA feature extraction
- Advanced data augmentation with Mixup
- Single model and ensemble training
- Comprehensive evaluation metrics and visualizations
- Automatic result saving and reporting

Author: Sleep Research Lab
Version: 2.0
================================================================================
"""

# =============================================================================
# IMPORTS AND SETUP
# =============================================================================

import argparse
import os
import gc
import sys
import copy
import json
import time
import random
import logging
import warnings
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from abc import ABC, abstractmethod
from contextlib import contextmanager
from functools import wraps

import numpy as np
import pandas as pd
from scipy import stats

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import autocast, GradScaler

from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    recall_score, precision_score, confusion_matrix,
    classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    cohen_kappa_score, matthews_corrcoef,
    top_k_accuracy_score, roc_auc_score
)

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')

# =============================================================================
# LOGGING SETUP
# =============================================================================

class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output."""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        record.levelname = f"{color}{record.levelname}{reset}"
        return super().format(record)


def setup_logging(save_dir: str, level: int = logging.INFO) -> logging.Logger:
    """Setup logging with both file and console handlers."""
    logger = logging.getLogger('SleepCNN')
    logger.setLevel(level)
    logger.handlers.clear()
    
    # Console handler with colors
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColoredFormatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    ))
    logger.addHandler(console_handler)
    
    # File handler
    os.makedirs(save_dir, exist_ok=True)
    file_handler = logging.FileHandler(
        os.path.join(save_dir, 'training.log'),
        mode='w'
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(file_handler)
    
    return logger

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the experiment with validation."""
    
    # Paths
    data_dir: str = "data"
    save_dir: str = "runs/eeg-experiment"
    
    # Data configuration
    samples_per_class: int = 2500
    val_split: float = 0.15
    test_split: float = 0.15
    
    # MF-DFA parameters
    mfdfa_scales: List[int] = field(default_factory=lambda: [16, 32, 64, 128, 256])
    mfdfa_q_values: List[float] = field(default_factory=lambda: [-4.0, -2.0, 0.0, 2.0, 4.0])
    num_segments: int = 4
    
    # Model architecture
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    hidden_dim: int = 512
    dropout: float = 0.3
    
    # Training parameters
    batch_size: int = 128
    learning_rate: float = 0.002
    weight_decay: float = 5e-4
    epochs: int = 200
    patience: int = 40
    
    # Ensemble configuration
    n_ensemble: int = 7
    ensemble_epochs: int = 100
    ensemble_patience: int = 20
    
    # Feature extraction
    batch_extract: int = 512
    
    # Mixed precision and device
    use_amp: bool = True
    device: str = field(default_factory=lambda: 'cuda' if torch.cuda.is_available() else 'cpu')
    seed: int = 42
    
    # File mappings
    file_class_map: Dict[str, str] = field(default_factory=lambda: {
        'bal_healthy': 'Healthy',
        'bal_ins': 'Insomnia',
        'bal_narco': 'Narcolepsy',
        'bal_nfle': 'NFLE',
        'bal_plm': 'PLM',
        'bal_rbd': 'RBD',
        'bal_sdb': 'SDB',
    })
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()
        self._ensure_even_channels()
        os.makedirs(self.save_dir, exist_ok=True)
    
    def _validate(self):
        """Validate configuration parameters."""
        assert 0 < self.val_split < 1, "val_split must be between 0 and 1"
        assert 0 < self.test_split < 1, "test_split must be between 0 and 1"
        assert self.val_split + self.test_split < 1, "Sum of splits must be < 1"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert 0 <= self.dropout < 1, "dropout must be between 0 and 1"
    
    def _ensure_even_channels(self):
        """Ensure all channel values are even for proper concatenation."""
        self.cnn_channels = [c if c % 2 == 0 else c + 1 for c in self.cnn_channels]
    
    def save(self, path: str):
        """Save configuration to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentConfig':
        """Load configuration from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            return cls(**json.load(f))

# =============================================================================
# UTILITIES
# =============================================================================

class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None
        self.elapsed = 0
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
    
    @property
    def minutes(self) -> float:
        return self.elapsed / 60


def set_seed(seed: int, deterministic: bool = False):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def get_device_info() -> Dict[str, Any]:
    """Get device information."""
    info = {
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
    }
    
    if torch.cuda.is_available():
        info.update({
            'gpu_name': torch.cuda.get_device_name(0),
            'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / 1e9,
            'cuda_version': torch.version.cuda,
        })
    
    return info


def convert_to_serializable(obj: Any) -> Any:
    """Convert numpy/torch objects to JSON-serializable format."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj

# =============================================================================
# FEATURE EXTRACTORS
# =============================================================================

class BaseFeatureExtractor(ABC):
    """Abstract base class for feature extractors."""
    
    @abstractmethod
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Extract features from a batch of signals."""
        pass
    
    @property
    @abstractmethod
    def n_features(self) -> int:
        """Return number of features extracted."""
        pass


class GPUAcceleratedMFDFA(BaseFeatureExtractor):
    """GPU-Accelerated Multifractal Detrended Fluctuation Analysis."""
    
    def __init__(
        self,
        scales: List[int] = None,
        q_values: List[float] = None,
        order: int = 1,
        device: str = 'cuda'
    ):
        self.scales = scales or [16, 32, 64, 128, 256]
        self.q_values = q_values or [-4.0, -2.0, 0.0, 2.0, 4.0]
        self.order = order
        self.device = device
        self._n_features = len(self.q_values) + 8
        self._precompute_matrices()
    
    def _precompute_matrices(self):
        """Pre-compute trend fitting matrices for efficiency."""
        self.trend_matrices = {}
        self.design_matrices = {}
        
        for scale in self.scales:
            x = torch.arange(scale, dtype=torch.float32, device=self.device)
            
            if self.order == 1:
                X = torch.stack([torch.ones(scale, device=self.device), x], dim=1)
            else:
                X = torch.stack([torch.ones(scale, device=self.device), x, x**2], dim=1)
            
            self.trend_matrices[scale] = torch.linalg.pinv(X)
            self.design_matrices[scale] = X
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    @torch.no_grad()
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Extract MF-DFA features for batch of signals."""
        batch_size, N = signals.shape
        
        # Move to GPU
        signals_gpu = torch.tensor(signals, dtype=torch.float32, device=self.device)
        
        # Compute profile (cumulative sum of centered signal)
        centered = signals_gpu - signals_gpu.mean(dim=1, keepdim=True)
        profiles = torch.cumsum(centered, dim=1)
        
        # Get valid scales
        valid_scales = [s for s in self.scales if s <= N // 4]
        
        if len(valid_scales) < 2:
            return np.zeros((batch_size, self._n_features), dtype=np.float32)
        
        # Compute fluctuation function for each q and scale
        Fq_matrix = torch.zeros(
            batch_size, len(self.q_values), len(valid_scales),
            device=self.device
        )
        
        for j, scale in enumerate(valid_scales):
            variances = self._compute_fluctuations(profiles, scale)
            for i, q in enumerate(self.q_values):
                Fq_matrix[:, i, j] = self._compute_Fq(variances, q)
        
        # Compute Hurst exponents
        log_scales = torch.log(torch.tensor(valid_scales, dtype=torch.float32, device=self.device))
        hq = self._compute_hurst_exponents(Fq_matrix, log_scales, batch_size)
        
        # Extract derived features
        features = self._extract_derived_features(hq, batch_size)
        
        return features.cpu().numpy()
    
    def _compute_fluctuations(self, profiles: torch.Tensor, scale: int) -> torch.Tensor:
        """Compute fluctuations for given scale."""
        batch_size, N = profiles.shape
        n_segments = N // scale
        
        if n_segments < 2:
            return torch.full((batch_size, 1), float('nan'), device=self.device)
        
        # Reshape into segments
        truncated = profiles[:, :n_segments * scale].contiguous()
        segments = truncated.reshape(batch_size * n_segments, scale)
        
        # Detrend using pre-computed matrices
        coeffs = torch.mm(segments, self.trend_matrices[scale].T)
        trends = torch.mm(coeffs, self.design_matrices[scale].T)
        
        # Compute variance of residuals
        residuals = segments - trends
        variances = (residuals ** 2).mean(dim=1).reshape(batch_size, n_segments)
        
        return variances
    
    def _compute_Fq(self, variances: torch.Tensor, q: float) -> torch.Tensor:
        """Compute q-th order fluctuation function."""
        batch_size = variances.shape[0]
        Fq = torch.zeros(batch_size, device=self.device)
        
        valid_mask = (variances > 0) & torch.isfinite(variances)
        
        for i in range(batch_size):
            valid = variances[i][valid_mask[i]]
            if len(valid) < 2:
                Fq[i] = float('nan')
            elif abs(q) < 1e-6:
                Fq[i] = torch.exp(0.5 * torch.log(valid).mean())
            else:
                Fq[i] = torch.pow(torch.pow(valid, q/2).mean(), 1/q)
        
        return Fq
    
    def _compute_hurst_exponents(
        self,
        Fq_matrix: torch.Tensor,
        log_scales: torch.Tensor,
        batch_size: int
    ) -> torch.Tensor:
        """Compute generalized Hurst exponents."""
        hq = torch.zeros(batch_size, len(self.q_values), device=self.device)
        
        for i in range(len(self.q_values)):
            for b in range(batch_size):
                fq = Fq_matrix[b, i, :]
                valid_mask = torch.isfinite(fq) & (fq > 0)
                
                if valid_mask.sum() >= 2:
                    log_fq = torch.log(fq[valid_mask])
                    log_s = log_scales[valid_mask]
                    
                    # Linear regression
                    x_mean = log_s.mean()
                    y_mean = log_fq.mean()
                    numerator = ((log_s - x_mean) * (log_fq - y_mean)).sum()
                    denominator = ((log_s - x_mean) ** 2).sum()
                    
                    hq[b, i] = numerator / (denominator + 1e-10)
                else:
                    hq[b, i] = 0.5
        
        return hq
    
    def _extract_derived_features(self, hq: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Extract derived features from Hurst exponents."""
        features = [hq]
        
        mid_idx = len(self.q_values) // 2
        h2 = hq[:, mid_idx:mid_idx+1]
        features.append(h2)
        
        # Multifractal strength
        mf_strength = (hq[:, 0] - hq[:, -1]).unsqueeze(1)
        features.append(mf_strength)
        
        # Alpha width
        alpha_width = torch.abs(torch.diff(hq, dim=1)).mean(dim=1, keepdim=True)
        features.append(alpha_width)
        
        # Statistics
        features.append(hq.mean(dim=1, keepdim=True))
        features.append(hq.std(dim=1, keepdim=True))
        
        # Long-range correlation
        lrc = h2 - 0.5
        features.append(lrc)
        
        # Curvature
        if len(self.q_values) >= 3:
            curvature = (hq[:, 0] - 2 * hq[:, mid_idx] + hq[:, -1]).unsqueeze(1)
        else:
            curvature = torch.zeros(batch_size, 1, device=self.device)
        features.append(curvature)
        
        all_features = torch.cat(features, dim=1)
        return torch.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0)


class SpectralFeatureExtractor(BaseFeatureExtractor):
    """GPU-accelerated spectral feature extraction."""
    
    BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50)]
    
    def __init__(self, fs: float = 256.0, device: str = 'cuda'):
        self.fs = fs
        self.device = device
        self._n_features = len(self.BANDS) + 3
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    @torch.no_grad()
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Extract spectral features for batch."""
        batch_size, N = signals.shape
        
        signals_gpu = torch.tensor(signals, dtype=torch.float32, device=self.device)
        
        # Apply Hanning window
        window = torch.hann_window(N, device=self.device)
        windowed = signals_gpu * window
        
        # Compute PSD
        fft_result = torch.fft.rfft(windowed, dim=1)
        psd = torch.abs(fft_result) ** 2 / N
        freqs = torch.fft.rfftfreq(N, 1.0 / self.fs).to(self.device)
        
        total_power = psd.sum(dim=1, keepdim=True) + 1e-10
        features = []
        
        # Band powers
        for low, high in self.BANDS:
            mask = (freqs >= low) & (freqs <= high)
            band_power = psd[:, mask].sum(dim=1, keepdim=True) / total_power
            features.append(band_power)
        
        # Spectral entropy
        psd_norm = torch.clamp(psd / total_power, min=1e-10)
        spectral_entropy = -torch.sum(psd_norm * torch.log2(psd_norm), dim=1, keepdim=True)
        spectral_entropy /= np.log2(psd.shape[1])
        features.append(spectral_entropy)
        
        # Spectral centroid
        centroid = torch.sum(freqs * psd, dim=1, keepdim=True) / total_power / self.fs
        features.append(centroid)
        
        # Peak frequency
        peak_idx = torch.argmax(psd, dim=1)
        peak_freq = (freqs[peak_idx] / self.fs).unsqueeze(1)
        features.append(peak_freq)
        
        all_features = torch.cat(features, dim=1)
        return torch.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy()


class HiguchiFractalDimension(BaseFeatureExtractor):
    """Higuchi Fractal Dimension calculator."""
    
    def __init__(self, k_max: int = 8):
        self.k_max = k_max
        self._n_features = 1
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Compute Higuchi FD for batch."""
        batch_size, N = signals.shape
        
        k_values = np.arange(1, min(self.k_max + 1, N // 4))
        if len(k_values) < 2:
            return np.full((batch_size, 1), 1.5, dtype=np.float32)
        
        L_means = np.zeros((batch_size, len(k_values)))
        
        for idx, k in enumerate(k_values):
            L_k = []
            for m in range(1, k + 1):
                indices = np.arange(m - 1, N, k)
                if len(indices) > 1:
                    diffs = np.abs(np.diff(signals[:, indices], axis=1))
                    L_m = diffs.sum(axis=1) * (N - 1) / (k * len(indices) * k)
                    L_k.append(L_m)
            
            if L_k:
                L_means[:, idx] = np.mean(L_k, axis=0)
        
        # Compute FD via linear regression
        fd = np.full(batch_size, 1.5)
        log_k = np.log(k_values + 1e-10)
        
        for b in range(batch_size):
            log_L = np.log(L_means[b] + 1e-10)
            valid = np.isfinite(log_L) & (L_means[b] > 0)
            
            if np.sum(valid) >= 2:
                try:
                    slope, _ = np.polyfit(log_k[valid], log_L[valid], 1)
                    fd[b] = np.clip(-slope, 1.0, 2.0)
                except:
                    pass
        
        return fd.reshape(-1, 1).astype(np.float32)


class StatisticalFeatureExtractor(BaseFeatureExtractor):
    """Statistical feature extraction."""
    
    PERCENTILES = [5, 25, 50, 75, 95]
    
    def __init__(self):
        self._n_features = 12
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Extract statistical features."""
        features = []
        
        # Basic statistics
        features.append(signals.mean(axis=1, keepdims=True))
        features.append(signals.std(axis=1, keepdims=True))
        
        # Higher order statistics
        try:
            features.append(stats.skew(signals, axis=1).reshape(-1, 1))
            features.append(stats.kurtosis(signals, axis=1).reshape(-1, 1))
        except:
            features.append(np.zeros((signals.shape[0], 1)))
            features.append(np.zeros((signals.shape[0], 1)))
        
        # Percentiles
        for p in self.PERCENTILES:
            features.append(np.percentile(signals, p, axis=1).reshape(-1, 1))
        
        # Zero-crossing rate
        zero_cross = np.sum(np.diff(np.sign(signals), axis=1) != 0, axis=1) / signals.shape[1]
        features.append(zero_cross.reshape(-1, 1))
        
        # RMS
        rms = np.sqrt(np.mean(signals ** 2, axis=1, keepdims=True))
        features.append(rms)
        
        # Peak-to-peak
        ptp = signals.max(axis=1, keepdims=True) - signals.min(axis=1, keepdims=True)
        features.append(ptp)
        
        result = np.hstack(features).astype(np.float32)
        return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


class SegmentHurstExtractor(BaseFeatureExtractor):
    """Segment-level Hurst exponent estimation."""
    
    def __init__(self, num_segments: int = 4):
        self.num_segments = num_segments
        self._n_features = 4
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    def extract_batch(self, signals: np.ndarray) -> np.ndarray:
        """Extract segment-level Hurst estimates."""
        batch_size, N = signals.shape
        seg_len = N // self.num_segments
        
        segment_hurst = []
        
        for seg_idx in range(self.num_segments):
            seg_start = seg_idx * seg_len
            seg_end = seg_start + seg_len
            seg = signals[:, seg_start:seg_end]
            
            # R/S analysis
            mean = seg.mean(axis=1, keepdims=True)
            centered = seg - mean
            cumsum = np.cumsum(centered, axis=1)
            
            R = cumsum.max(axis=1) - cumsum.min(axis=1)
            S = seg.std(axis=1) + 1e-10
            RS = R / S
            
            H = np.log(RS + 1) / np.log(seg_len)
            H = np.clip(H, 0.1, 0.9)
            segment_hurst.append(H)
        
        segment_hurst = np.array(segment_hurst).T
        
        return np.column_stack([
            segment_hurst.mean(axis=1),
            segment_hurst.std(axis=1),
            segment_hurst.min(axis=1),
            segment_hurst.max(axis=1)
        ]).astype(np.float32)


class CombinedFeatureExtractor:
    """Combined feature extractor using multiple methods."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = config.device
        
        # Initialize extractors
        self.extractors = {
            'mfdfa': GPUAcceleratedMFDFA(
                scales=config.mfdfa_scales,
                q_values=config.mfdfa_q_values,
                device=config.device
            ),
            'spectral': SpectralFeatureExtractor(device=config.device),
            'hfd': HiguchiFractalDimension(),
            'statistical': StatisticalFeatureExtractor(),
            'segment_hurst': SegmentHurstExtractor(config.num_segments)
        }
        
        self._n_features = sum(e.n_features for e in self.extractors.values())
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    def extract_batch(
        self,
        signals: np.ndarray,
        batch_size: int = 512,
        show_progress: bool = True
    ) -> np.ndarray:
        """Extract all features with GPU acceleration."""
        n_samples = len(signals)
        all_features = []
        
        iterator = range(0, n_samples, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Feature Extraction", leave=True)
        
        for start in iterator:
            end = min(start + batch_size, n_samples)
            batch = signals[start:end].astype(np.float32)
            
            batch_features = []
            
            for name, extractor in self.extractors.items():
                try:
                    features = extractor.extract_batch(batch)
                    batch_features.append(features)
                except Exception as e:
                    # Fallback to zeros on error
                    batch_features.append(
                        np.zeros((len(batch), extractor.n_features), dtype=np.float32)
                    )
            
            combined = np.hstack(batch_features)
            combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
            all_features.append(combined)
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return np.vstack(all_features)

# =============================================================================
# DATA HANDLING
# =============================================================================

class DataLoader_:
    """Data loading and preprocessing utilities."""
    
    @staticmethod
    def load_all_data(
        data_dir: str,
        file_map: Dict[str, str],
        logger: logging.Logger
    ) -> Tuple[Dict[str, np.ndarray], List[str]]:
        """Load all CSV files from directory."""
        all_data = {}
        class_names = []
        
        logger.info(f"Loading data from: {data_dir}")
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Directory not found: {data_dir}")
        
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        logger.info(f"Found {len(csv_files)} CSV files")
        
        for fname, cname in file_map.items():
            filepath = None
            for f in csv_files:
                if f.lower().startswith(fname.lower()):
                    filepath = os.path.join(data_dir, f)
                    break
            
            if filepath is None:
                logger.warning(f"File not found: {fname}")
                continue
            
            try:
                df = pd.read_csv(filepath, header=None)
                data = df.values.astype(np.float32)
                data = np.nan_to_num(data, nan=0.0)
                
                # Remove flat signals
                row_std = np.std(data, axis=1)
                valid = row_std > 1e-6
                data = data[valid]
                
                if len(data) > 0:
                    all_data[cname] = data
                    class_names.append(cname)
                    logger.info(f"  ✓ {cname}: {len(data)} samples, length: {data.shape[1]}")
                    
            except Exception as e:
                logger.error(f"Error loading {fname}: {e}")
        
        return all_data, class_names
    
    @staticmethod
    def preprocess_and_extract(
        all_data: Dict[str, np.ndarray],
        class_names: List[str],
        extractor: CombinedFeatureExtractor,
        samples_per_class: int,
        batch_size: int,
        logger: logging.Logger
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Preprocess data and extract features."""
        X_signals = []
        X_features = []
        y = []
        
        logger.info(f"Processing {len(class_names)} classes...")
        
        for i, cname in enumerate(class_names):
            data = all_data[cname]
            n = len(data)
            
            # Sample data
            if n >= samples_per_class:
                idx = np.random.choice(n, samples_per_class, replace=False)
            else:
                idx = np.random.choice(n, samples_per_class, replace=True)
            
            sampled = data[idx].copy()
            
            # Normalize
            sampled = sampled - sampled.mean(axis=1, keepdims=True)
            stds = sampled.std(axis=1, keepdims=True)
            stds[stds < 1e-8] = 1.0
            sampled = sampled / stds
            
            logger.info(f"  Extracting features for {cname}...")
            features = extractor.extract_batch(sampled, batch_size=batch_size)
            
            X_signals.append(sampled)
            X_features.append(features)
            y.extend([i] * samples_per_class)
        
        # Stack and shuffle
        X_signals = np.vstack(X_signals).astype(np.float32)
        X_features = np.vstack(X_features).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        
        idx = np.random.permutation(len(y))
        return X_signals[idx], X_features[idx], y[idx]


class HybridDataset(Dataset):
    """Dataset combining signals and features with augmentation."""
    
    def __init__(
        self,
        signals: np.ndarray,
        features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False
    ):
        self.signals = torch.tensor(signals, dtype=torch.float32).unsqueeze(1)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.augment = augment
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = self.signals[idx].clone()
        feat = self.features[idx].clone()
        y = self.labels[idx]
        
        if self.augment:
            sig, feat = self._apply_augmentation(sig, feat)
        
        return sig, feat, y
    
    def _apply_augmentation(
        self,
        sig: torch.Tensor,
        feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random augmentations."""
        # Gaussian noise
        if random.random() > 0.3:
            noise = torch.randn_like(sig) * random.uniform(0.01, 0.05)
            sig = sig + noise
        
        # Amplitude scaling
        if random.random() > 0.5:
            sig = sig * random.uniform(0.85, 1.15)
        
        # Time shift
        if random.random() > 0.5:
            shift = random.randint(-50, 50)
            sig = torch.roll(sig, shift, dims=-1)
        
        # Random masking
        if random.random() > 0.7:
            mask_len = random.randint(10, 50)
            mask_start = random.randint(0, sig.shape[-1] - mask_len)
            sig[:, mask_start:mask_start + mask_len] = 0
        
        # Feature noise
        if random.random() > 0.5:
            feat = feat + torch.randn_like(feat) * 0.03
        
        return sig, feat


def mixup_collate_fn(batch):
    """Collate function with optional Mixup augmentation."""
    signals, features, labels = zip(*batch)
    
    signals = torch.stack(signals)
    features = torch.stack(features)
    labels = torch.tensor(labels)
    
    if random.random() < 0.5:
        lam = np.random.beta(0.4, 0.4)
        batch_size = signals.size(0)
        index = torch.randperm(batch_size)
        
        mixed_signals = lam * signals + (1 - lam) * signals[index]
        mixed_features = lam * features + (1 - lam) * features[index]
        
        return mixed_signals, mixed_features, labels, labels[index], lam
    
    return signals, features, labels, labels, 1.0

# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation block for 1D signals."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excite(y).view(b, c, 1)
        return x * y


class ResBlock1D(nn.Module):
    """1D Residual Block with Squeeze-Excitation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.se = SEBlock1D(out_channels)
        
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels)
            ) if in_channels != out_channels or stride != 1
            else nn.Identity()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        
        return F.relu(out + residual, inplace=True)


class CNNBranch(nn.Module):
    """Multi-scale CNN branch for signal processing."""
    
    def __init__(self, channels: List[int], dropout: float = 0.3):
        super().__init__()
        
        first_ch = channels[0]
        half_ch = first_ch // 2
        
        # Multi-scale convolutions
        self.conv_small = nn.Sequential(
            nn.Conv1d(1, half_ch, 7, 2, 3, bias=False),
            nn.BatchNorm1d(half_ch),
            nn.ReLU(inplace=True)
        )
        self.conv_large = nn.Sequential(
            nn.Conv1d(1, half_ch, 31, 2, 15, bias=False),
            nn.BatchNorm1d(half_ch),
            nn.ReLU(inplace=True)
        )
        
        self.pool = nn.MaxPool1d(2)
        
        # Residual blocks
        self.blocks = nn.ModuleList()
        in_ch = first_ch
        for out_ch in channels[1:]:
            self.blocks.append(ResBlock1D(in_ch, out_ch, stride=2, dropout=dropout))
            in_ch = out_ch
        
        self.global_avg = nn.AdaptiveAvgPool1d(1)
        self.global_max = nn.AdaptiveMaxPool1d(1)
        
        self.out_dim = channels[-1] * 2
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multi-scale feature extraction
        x_small = self.conv_small(x)
        x_large = self.conv_large(x)
        x = torch.cat([x_small, x_large], dim=1)
        x = self.pool(x)
        
        # Residual blocks
        for block in self.blocks:
            x = block(x)
        
        # Global pooling
        avg = self.global_avg(x).squeeze(-1)
        mx = self.global_max(x).squeeze(-1)
        
        return torch.cat([avg, mx], dim=1)


class FractalBranch(nn.Module):
    """MLP branch for fractal features."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )
        
        self.out_dim = output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridModel(nn.Module):
    """Hybrid CNN + Fractal model with attention-based fusion."""
    
    def __init__(
        self,
        signal_length: int,
        feature_dim: int,
        n_classes: int,
        cnn_channels: List[int],
        hidden_dim: int = 512,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.n_classes = n_classes
        
        # Branches
        self.cnn = CNNBranch(cnn_channels, dropout)
        self.fractal = FractalBranch(feature_dim, hidden_dim, hidden_dim // 2, dropout)
        
        fusion_dim = self.cnn.out_dim + self.fractal.out_dim
        
        # Attention-based fusion
        self.attention = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_dim // 4, fusion_dim),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            
            nn.Linear(hidden_dim // 2, n_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, signal: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        cnn_feat = self.cnn(signal)
        frac_feat = self.fractal(features)
        
        combined = torch.cat([cnn_feat, frac_feat], dim=1)
        attn = self.attention(combined)
        combined = combined * attn
        
        return self.classifier(combined)

# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class FocalLoss(nn.Module):
    """Focal Loss with optional label smoothing."""
    
    def __init__(
        self,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        n_classes: int = 7
    ):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.n_classes = max(n_classes, 2)
    
    def forward(
        self,
        pred: torch.Tensor,
        y1: torch.Tensor,
        y2: Optional[torch.Tensor] = None,
        lam: float = 1.0
    ) -> torch.Tensor:
        loss1 = self._compute_loss(pred, y1)
        
        if y2 is not None and lam < 1.0:
            loss2 = self._compute_loss(pred, y2)
            return lam * loss1 + (1 - lam) * loss2
        
        return loss1
    
    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(-1)
        
        if n_classes <= 1:
            return F.cross_entropy(pred, target)
        
        # Label smoothing
        with torch.no_grad():
            smooth = torch.full_like(pred, self.smoothing / (n_classes - 1))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        # Focal weight
        p = F.softmax(pred, dim=-1)
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
        focal = (1 - pt) ** self.gamma
        
        # Cross-entropy with smoothing
        log_p = F.log_softmax(pred, dim=-1)
        ce = -torch.sum(smooth * log_p, dim=-1)
        
        return (focal * ce).mean()

# =============================================================================
# METRICS AND EVALUATION
# =============================================================================

class MetricsCalculator:
    """Comprehensive metrics calculation."""
    
    def __init__(self, class_names: List[str], n_classes: int):
        self.class_names = class_names
        self.n_classes = n_classes
    
    def compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict[str, Any]:
        """Compute all evaluation metrics."""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Additional metrics
        metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)
        metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
        
        # Top-k accuracy
        if self.n_classes > 2:
            try:
                metrics['top2_accuracy'] = top_k_accuracy_score(y_true, y_probs, k=2)
                if self.n_classes > 3:
                    metrics['top3_accuracy'] = top_k_accuracy_score(y_true, y_probs, k=3)
            except:
                pass
        
        # Per-class metrics
        metrics['per_class'] = self._compute_per_class_metrics(y_true, y_pred)
        
        # ROC-AUC
        metrics.update(self._compute_roc_auc(y_true, y_probs))
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def _compute_per_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Compute per-class precision, recall, and F1."""
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        per_class = {}
        for i, name in enumerate(self.class_names):
            if i < len(precision):
                per_class[name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i])
                }
        
        return per_class
    
    def _compute_roc_auc(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict[str, float]:
        """Compute ROC-AUC scores."""
        try:
            if self.n_classes == 2:
                return {'roc_auc': roc_auc_score(y_true, y_probs[:, 1])}
            else:
                y_true_bin = label_binarize(y_true, classes=range(self.n_classes))
                return {
                    'roc_auc_ovr': roc_auc_score(y_true_bin, y_probs, average='weighted', multi_class='ovr'),
                    'roc_auc_ovo': roc_auc_score(y_true_bin, y_probs, average='weighted', multi_class='ovo')
                }
        except:
            return {'roc_auc': 0.0}
    
    def compute_roc_curves(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """Compute ROC curves for all classes."""
        y_true_bin = label_binarize(y_true, classes=range(self.n_classes))
        
        if self.n_classes == 2:
            y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])
        
        roc_data = {}
        
        # Per-class ROC
        for i in range(self.n_classes):
            fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_data[self.class_names[i]] = {
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds,
                'auc': auc(fpr, tpr)
            }
        
        # Micro-average
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
        roc_data['micro'] = {
            'fpr': fpr_micro,
            'tpr': tpr_micro,
            'auc': auc(fpr_micro, tpr_micro)
        }
        
        # Macro-average
        all_fpr = np.unique(np.concatenate([roc_data[name]['fpr'] for name in self.class_names]))
        mean_tpr = np.zeros_like(all_fpr)
        for name in self.class_names:
            mean_tpr += np.interp(all_fpr, roc_data[name]['fpr'], roc_data[name]['tpr'])
        mean_tpr /= self.n_classes
        
        roc_data['macro'] = {
            'fpr': all_fpr,
            'tpr': mean_tpr,
            'auc': auc(all_fpr, mean_tpr)
        }
        
        return roc_data
    
    def compute_pr_curves(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """Compute Precision-Recall curves."""
        y_true_bin = label_binarize(y_true, classes=range(self.n_classes))
        
        if self.n_classes == 2:
            y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])
        
        pr_data = {}
        
        for i in range(self.n_classes):
            precision, recall, thresholds = precision_recall_curve(y_true_bin[:, i], y_probs[:, i])
            ap = average_precision_score(y_true_bin[:, i], y_probs[:, i])
            
            pr_data[self.class_names[i]] = {
                'precision': precision,
                'recall': recall,
                'thresholds': thresholds,
                'ap': ap
            }
        
        return pr_data

# =============================================================================
# TRAINER
# =============================================================================

class Trainer:
    """Training orchestrator for single and ensemble models."""
    
    def __init__(
        self,
        config: ExperimentConfig,
        logger: logging.Logger,
        metrics_calculator: MetricsCalculator
    ):
        self.config = config
        self.logger = logger
        self.metrics = metrics_calculator
        self.scaler = GradScaler() if config.use_amp else None
    
    def train_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Any
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in loader:
            sig, feat, y1, y2, lam = batch
            sig = sig.to(self.config.device)
            feat = feat.to(self.config.device)
            y1 = y1.to(self.config.device)
            y2 = y2.to(self.config.device)
            
            optimizer.zero_grad(set_to_none=True)
            
            if self.scaler:
                with autocast():
                    out = model(sig, feat)
                    loss = criterion(out, y1, y2, lam)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                out = model(sig, feat)
                loss = criterion(out, y1, y2, lam)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            scheduler.step()
            
            preds = out.argmax(dim=1)
            correct += (preds == y1).sum().item()
            total += y1.size(0)
            total_loss += loss.item() * y1.size(0)
        
        return total_loss / total, correct / total
    
    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        compute_full: bool = False
    ) -> Dict[str, Any]:
        """Evaluate model on given loader."""
        model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        for sig, feat, y in loader:
            sig = sig.to(self.config.device)
            feat = feat.to(self.config.device)
            y = y.to(self.config.device)
            
            if self.config.use_amp:
                with autocast():
                    out = model(sig, feat)
            else:
                out = model(sig, feat)
            
            loss = criterion._compute_loss(out.float(), y)
            probs = F.softmax(out.float(), dim=-1)
            
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            total_loss += loss.item() * y.size(0)
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.vstack(all_probs)
        
        result = {
            'loss': total_loss / len(all_labels),
            'acc': accuracy_score(all_labels, all_preds),
            'bal_acc': balanced_accuracy_score(all_labels, all_preds),
            'f1': f1_score(all_labels, all_preds, average='weighted'),
            'preds': all_preds,
            'labels': all_labels,
            'probs': all_probs,
        }
        
        if compute_full:
            result['full_metrics'] = self.metrics.compute_all_metrics(all_labels, all_preds, all_probs)
            result['roc_curves'] = self.metrics.compute_roc_curves(all_labels, all_probs)
            result['pr_curves'] = self.metrics.compute_pr_curves(all_labels, all_probs)
        
        return result
    
    def train_single_model(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader
    ) -> Tuple[nn.Module, Dict[str, List], Dict[str, Any]]:
        """Train a single model with early stopping."""
        criterion = FocalLoss(gamma=2.0, smoothing=0.1, n_classes=model.n_classes)
        optimizer = AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.config.learning_rate,
            epochs=self.config.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        history = {
            'epoch': [], 'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'val_bal_acc': [], 'val_f1': [],
            'test_loss': [], 'test_acc': [], 'test_bal_acc': [], 'test_f1': [],
            'lr': []
        }
        
        best = {'acc': 0, 'bal_acc': 0, 'f1': 0, 'epoch': 0}
        best_state = None
        patience_counter = 0
        
        self.logger.info("Starting single model training...")
        self.logger.info(f"{'Ep':>4} | {'TrLoss':>7} | {'TrAcc':>6} | {'VaAcc':>6} | {'VaBal':>6} | {'TeAcc':>6}")
        self.logger.info("-" * 60)
        
        for epoch in range(self.config.epochs):
            # Train
            tr_loss, tr_acc = self.train_epoch(model, train_loader, optimizer, criterion, scheduler)
            
            # Evaluate
            val_res = self.evaluate(model, val_loader, criterion)
            test_res = self.evaluate(model, test_loader, criterion)
            
            # Record history
            history['epoch'].append(epoch + 1)
            history['train_loss'].append(tr_loss)
            history['train_acc'].append(tr_acc)
            history['val_loss'].append(val_res['loss'])
            history['val_acc'].append(val_res['acc'])
            history['val_bal_acc'].append(val_res['bal_acc'])
            history['val_f1'].append(val_res['f1'])
            history['test_loss'].append(test_res['loss'])
            history['test_acc'].append(test_res['acc'])
            history['test_bal_acc'].append(test_res['bal_acc'])
            history['test_f1'].append(test_res['f1'])
            history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Check improvement
            score = val_res['bal_acc'] * 0.6 + val_res['f1'] * 0.4
            best_score = best['bal_acc'] * 0.6 + best['f1'] * 0.4
            
            status = ""
            if score > best_score:
                best = {'acc': val_res['acc'], 'bal_acc': val_res['bal_acc'], 'f1': val_res['f1'], 'epoch': epoch + 1}
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
                status = " ★"
                
                torch.save(
                    {'model': model.state_dict(), 'epoch': epoch + 1, 'metrics': best},
                    os.path.join(self.config.save_dir, 'best_single_model.pth')
                )
            else:
                patience_counter += 1
            
            # Log progress
            if (epoch + 1) % 5 == 0 or status or epoch == 0:
                self.logger.info(
                    f"{epoch+1:>4} | {tr_loss:>7.4f} | {tr_acc:>6.3f} | "
                    f"{val_res['acc']:>6.3f} | {val_res['bal_acc']:>6.3f} | {test_res['acc']:>6.3f}{status}"
                )
            
            # Early stopping
            if patience_counter >= self.config.patience:
                self.logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Load best model
        if best_state:
            model.load_state_dict(best_state)
        
        return model, history, best
    
    def train_ensemble(
        self,
        X_signals: np.ndarray,
        X_features: np.ndarray,
        y: np.ndarray,
        test_loader: DataLoader,
        val_loader: DataLoader,
        signal_length: int,
        feature_dim: int,
        n_classes: int
    ) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
        """Train ensemble of models with diversity."""
        ensemble_probs_test = []
        ensemble_probs_val = []
        ensemble_history = []
        
        criterion = FocalLoss(gamma=2.0, smoothing=0.1, n_classes=n_classes)
        
        self.logger.info(f"Training {self.config.n_ensemble} ensemble models...")
        
        for m_idx in range(self.config.n_ensemble):
            self.logger.info(f"\n  Model {m_idx + 1}/{self.config.n_ensemble}")
            
            set_seed(self.config.seed + m_idx * 111)
            
            # Create diverse data split
            tr_idx, temp_idx = train_test_split(
                np.arange(len(y)),
                test_size=(self.config.val_split + self.config.test_split),
                stratify=y,
                random_state=self.config.seed + m_idx * 111
            )
            val_idx, _ = train_test_split(
                temp_idx,
                test_size=0.5,
                stratify=y[temp_idx],
                random_state=self.config.seed + m_idx * 111
            )
            
            # Create datasets
            tr_ds = HybridDataset(X_signals[tr_idx], X_features[tr_idx], y[tr_idx], augment=True)
            val_ds = HybridDataset(X_signals[val_idx], X_features[val_idx], y[val_idx], augment=False)
            
            sampler = WeightedRandomSampler(
                1.0 / np.bincount(y[tr_idx])[y[tr_idx]],
                len(tr_idx),
                replacement=True
            )
            
            tr_ld = DataLoader(
                tr_ds, batch_size=self.config.batch_size, sampler=sampler,
                drop_last=True, collate_fn=mixup_collate_fn, pin_memory=True
            )
            val_ld = DataLoader(val_ds, batch_size=self.config.batch_size * 2, shuffle=False, pin_memory=True)
            
            # Varied architecture
            channels = [c + random.choice([-8, -4, 0, 4, 8]) for c in self.config.cnn_channels]
            channels = [max(32, c) if c % 2 == 0 else max(32, c) + 1 for c in channels]
            dropout = max(0.1, min(0.5, self.config.dropout + random.uniform(-0.05, 0.05)))
            
            model = HybridModel(
                signal_length, feature_dim, n_classes,
                channels, self.config.hidden_dim, dropout
            ).to(self.config.device)
            
            lr = self.config.learning_rate * (0.8 + random.random() * 0.4)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=self.config.weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr, epochs=self.config.ensemble_epochs,
                steps_per_epoch=len(tr_ld), pct_start=0.1
            )
            
            best_e = {'bal_acc': 0, 'acc': 0, 'state': None}
            patience_e = 0
            model_hist = {'epoch': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_bal_acc': []}
            
            for epoch in range(self.config.ensemble_epochs):
                tr_loss, tr_acc = self.train_epoch(model, tr_ld, optimizer, criterion, scheduler)
                val_e = self.evaluate(model, val_ld, criterion)
                
                model_hist['epoch'].append(epoch + 1)
                model_hist['train_loss'].append(tr_loss)
                model_hist['train_acc'].append(tr_acc)
                model_hist['val_loss'].append(val_e['loss'])
                model_hist['val_acc'].append(val_e['acc'])
                model_hist['val_bal_acc'].append(val_e['bal_acc'])
                
                if val_e['bal_acc'] > best_e['bal_acc']:
                    best_e = {'bal_acc': val_e['bal_acc'], 'acc': val_e['acc'], 'state': copy.deepcopy(model.state_dict())}
                    patience_e = 0
                else:
                    patience_e += 1
                
                if patience_e >= self.config.ensemble_patience:
                    break
            
            ensemble_history.append({
                'model_idx': m_idx + 1,
                'channels': channels,
                'best_val_acc': best_e['acc'],
                'best_val_bal_acc': best_e['bal_acc'],
                'history': model_hist
            })
            
            self.logger.info(f"    Best: Acc={best_e['acc']:.3f}, Bal={best_e['bal_acc']:.3f}")
            
            # Load best and get predictions
            if best_e['state']:
                model.load_state_dict(best_e['state'])
            model.eval()
            
            probs_test = []
            probs_val = []
            
            with torch.no_grad():
                for sig, feat, _ in test_loader:
                    sig, feat = sig.to(self.config.device), feat.to(self.config.device)
                    if self.config.use_amp:
                        with autocast():
                            out = model(sig, feat)
                    else:
                        out = model(sig, feat)
                    probs_test.append(F.softmax(out.float(), dim=-1).cpu().numpy())
                
                for sig, feat, _ in val_loader:
                    sig, feat = sig.to(self.config.device), feat.to(self.config.device)
                    if self.config.use_amp:
                        with autocast():
                            out = model(sig, feat)
                    else:
                        out = model(sig, feat)
                    probs_val.append(F.softmax(out.float(), dim=-1).cpu().numpy())
            
            ensemble_probs_test.append(np.vstack(probs_test))
            ensemble_probs_val.append(np.vstack(probs_val))
            
            # Save model
            torch.save(
                {'model': model.state_dict(), 'config': {'channels': channels, 'dropout': dropout}},
                os.path.join(self.config.save_dir, f'ensemble_model_{m_idx + 1}.pth')
            )
            
            del model, optimizer, scheduler
            torch.cuda.empty_cache()
            gc.collect()
        
        return ensemble_history, np.mean(ensemble_probs_test, axis=0), np.mean(ensemble_probs_val, axis=0)

# =============================================================================
# VISUALIZATION
# =============================================================================

class Visualizer:
    """Comprehensive visualization for experiment results."""
    
    def __init__(self, config: ExperimentConfig, class_names: List[str]):
        self.config = config
        self.class_names = class_names
        self.save_dir = config.save_dir
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
    
    def plot_training_curves(self, history: Dict, title: str = "") -> str:
        """Plot comprehensive training curves."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'{title} Training Curves', fontsize=14, fontweight='bold')
        
        epochs = history['epoch']
        
        # Loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
        axes[0, 0].plot(epochs, history['val_loss'], 'g-', label='Validation', linewidth=2)
        axes[0, 0].plot(epochs, history['test_loss'], 'r--', label='Test', linewidth=2, alpha=0.7)
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
        axes[0, 1].plot(epochs, history['val_acc'], 'g-', label='Val', linewidth=2)
        axes[0, 1].plot(epochs, history['test_acc'], 'r--', label='Test', linewidth=2, alpha=0.7)
        axes[0, 1].axhline(0.9, color='gold', linestyle=':', linewidth=2, label='90% Target')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1.05])
        
        # Balanced Accuracy
        axes[0, 2].plot(epochs, history['val_bal_acc'], 'g-', label='Val Balanced', linewidth=2)
        axes[0, 2].plot(epochs, history['test_bal_acc'], 'r--', label='Test Balanced', linewidth=2, alpha=0.7)
        axes[0, 2].axhline(0.9, color='gold', linestyle=':', linewidth=2, label='90% Target')
        axes[0, 2].set_title('Balanced Accuracy')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Balanced Accuracy')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim([0, 1.05])
        
        # F1 Score
        axes[1, 0].plot(epochs, history['val_f1'], 'g-', label='Val F1', linewidth=2)
        axes[1, 0].plot(epochs, history['test_f1'], 'r--', label='Test F1', linewidth=2, alpha=0.7)
        axes[1, 0].axhline(0.9, color='gold', linestyle=':', linewidth=2, label='90% Target')
        axes[1, 0].set_title('F1 Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim([0, 1.05])
        
        # Learning Rate
        if 'lr' in history:
            axes[1, 1].plot(epochs, history['lr'], 'purple', linewidth=2)
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_yscale('log')
        
        # Summary
        axes[1, 2].axis('off')
        summary = f"""
Final Metrics:
• Train Acc: {history['train_acc'][-1]*100:.2f}%
• Val Acc: {history['val_acc'][-1]*100:.2f}%
• Test Acc: {history['test_acc'][-1]*100:.2f}%
• Val Balanced: {history['val_bal_acc'][-1]*100:.2f}%

Best Metrics:
• Best Val Acc: {max(history['val_acc'])*100:.2f}%
• Best Val Bal: {max(history['val_bal_acc'])*100:.2f}%

Total Epochs: {len(epochs)}
        """
        axes[1, 2].text(0.1, 0.5, summary, fontsize=11, family='monospace', verticalalignment='center')
        
        plt.tight_layout()
        path = os.path.join(self.save_dir, f'{title.lower().replace(" ", "_")}_training_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def plot_confusion_matrices(
        self,
        single_cm: np.ndarray,
        ensemble_cm: np.ndarray
    ) -> str:
        """Plot confusion matrices for both models."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle('Confusion Matrices Comparison (Test Set)', fontsize=14, fontweight='bold')
        
        # Single model
        single_cm_norm = single_cm / (single_cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(
            single_cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=self.class_names, yticklabels=self.class_names,
            ax=axes[0], vmin=0, vmax=1, cbar_kws={'label': 'Proportion'}
        )
        axes[0].set_title(f'Single Model\nAcc: {np.trace(single_cm)/single_cm.sum()*100:.1f}%')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('True')
        
        # Ensemble
        ensemble_cm_norm = ensemble_cm / (ensemble_cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(
            ensemble_cm_norm, annot=True, fmt='.2f', cmap='Greens',
            xticklabels=self.class_names, yticklabels=self.class_names,
            ax=axes[1], vmin=0, vmax=1, cbar_kws={'label': 'Proportion'}
        )
        axes[1].set_title(f'Ensemble ({self.config.n_ensemble} models)\nAcc: {np.trace(ensemble_cm)/ensemble_cm.sum()*100:.1f}%')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('True')
        
        plt.tight_layout()
        path = os.path.join(self.save_dir, 'confusion_matrices.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def plot_roc_curves(
        self,
        single_roc: Dict,
        ensemble_roc: Dict
    ) -> str:
        """Plot ROC curves for both models."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle('ROC Curves Comparison (Test Set)', fontsize=14, fontweight='bold')
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.class_names)))
        
        for ax, roc_data, title in [
            (axes[0], single_roc, 'Single Model'),
            (axes[1], ensemble_roc, f'Ensemble ({self.config.n_ensemble} models)')
        ]:
            for i, (name, color) in enumerate(zip(self.class_names, colors)):
                if name in roc_data:
                    ax.plot(
                        roc_data[name]['fpr'], roc_data[name]['tpr'],
                        color=color, linewidth=2,
                        label=f'{name} (AUC={roc_data[name]["auc"]:.3f})'
                    )
            
            ax.plot(
                roc_data['micro']['fpr'], roc_data['micro']['tpr'],
                'k--', linewidth=2, label=f'Micro-avg (AUC={roc_data["micro"]["auc"]:.3f})'
            )
            ax.plot([0, 1], [0, 1], 'gray', linestyle='--', alpha=0.5)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(title)
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = os.path.join(self.save_dir, 'roc_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def plot_per_class_comparison(
        self,
        single_metrics: Dict,
        ensemble_metrics: Dict
    ) -> str:
        """Plot per-class metric comparison."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Per-Class Metrics Comparison (Test Set)', fontsize=14, fontweight='bold')
        
        x = np.arange(len(self.class_names))
        width = 0.35
        
        for idx, (metric, title) in enumerate([('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1 Score')]):
            single_vals = [single_metrics['per_class'].get(name, {}).get(metric, 0) for name in self.class_names]
            ensemble_vals = [ensemble_metrics['per_class'].get(name, {}).get(metric, 0) for name in self.class_names]
            
            axes[idx].bar(x - width/2, single_vals, width, label='Single', color='steelblue', edgecolor='black')
            axes[idx].bar(x + width/2, ensemble_vals, width, label='Ensemble', color='seagreen', edgecolor='black')
            axes[idx].axhline(0.9, color='gold', linestyle='--', linewidth=2, label='90% Target')
            axes[idx].set_ylabel(title)
            axes[idx].set_title(f'{title} by Class')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(self.class_names, rotation=45, ha='right')
            axes[idx].legend(loc='lower right')
            axes[idx].set_ylim([0, 1.1])
            axes[idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        path = os.path.join(self.save_dir, 'per_class_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def plot_ensemble_comparison(self, ensemble_history: List[Dict]) -> str:
        """Plot ensemble models comparison."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Ensemble Models Comparison ({len(ensemble_history)} Models)', fontsize=14, fontweight='bold')
        
        # Training loss
        for hist in ensemble_history:
            axes[0, 0].plot(hist['history']['epoch'], hist['history']['train_loss'], alpha=0.7, label=f'Model {hist["model_idx"]}')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Validation accuracy
        for hist in ensemble_history:
            axes[0, 1].plot(hist['history']['epoch'], hist['history']['val_acc'], alpha=0.7, label=f'Model {hist["model_idx"]}')
        axes[0, 1].axhline(0.9, color='gold', linestyle='--', linewidth=2)
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1.05])
        
        # Best metrics bar chart
        model_names = [f'M{h["model_idx"]}' for h in ensemble_history]
        best_accs = [h['best_val_acc'] for h in ensemble_history]
        best_bal = [h['best_val_bal_acc'] for h in ensemble_history]
        
        x = np.arange(len(ensemble_history))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, best_accs, width, label='Accuracy', color='steelblue')
        axes[1, 0].bar(x + width/2, best_bal, width, label='Balanced Acc', color='seagreen')
        axes[1, 0].axhline(0.9, color='gold', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Best Validation Metrics')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(model_names)
        axes[1, 0].legend()
        axes[1, 0].set_ylim([0, 1.1])
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Architecture summary
        axes[1, 1].axis('off')
        arch_text = "Model Architectures:\n" + "=" * 30 + "\n\n"
        for hist in ensemble_history:
            arch_text += f"Model {hist['model_idx']}: {hist['channels']}\n"
            arch_text += f"  Acc: {hist['best_val_acc']*100:.1f}%, Bal: {hist['best_val_bal_acc']*100:.1f}%\n\n"
        axes[1, 1].text(0.1, 0.95, arch_text, fontsize=9, family='monospace', verticalalignment='top')
        
        plt.tight_layout()
        path = os.path.join(self.save_dir, 'ensemble_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return path
    
    def generate_all_plots(
        self,
        single_history: Dict,
        ensemble_history: List[Dict],
        single_metrics: Dict,
        ensemble_metrics: Dict,
        single_roc: Dict,
        ensemble_roc: Dict
    ) -> List[str]:
        """Generate all visualization plots."""
        plots = []
        
        # Training curves
        plots.append(self.plot_training_curves(single_history, "Single Model"))
        
        # Confusion matrices
        plots.append(self.plot_confusion_matrices(
            single_metrics['confusion_matrix'],
            ensemble_metrics['confusion_matrix']
        ))
        
        # ROC curves
        plots.append(self.plot_roc_curves(single_roc, ensemble_roc))
        
        # Per-class comparison
        plots.append(self.plot_per_class_comparison(single_metrics, ensemble_metrics))
        
        # Ensemble comparison
        plots.append(self.plot_ensemble_comparison(ensemble_history))
        
        return plots

# =============================================================================
# RESULTS SAVER
# =============================================================================

class ResultsSaver:
    """Save all experiment results to files."""
    
    def __init__(self, config: ExperimentConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.save_dir = config.save_dir
    
    def save_all(
        self,
        single_history: Dict,
        ensemble_history: List[Dict],
        single_metrics: Dict,
        ensemble_metrics: Dict,
        single_roc: Dict,
        ensemble_roc: Dict,
        y_test: np.ndarray,
        single_preds: np.ndarray,
        ensemble_preds: np.ndarray,
        single_probs: np.ndarray,
        ensemble_probs: np.ndarray,
        class_names: List[str],
        training_times: Dict[str, float]
    ):
        """Save all results to files."""
        self.logger.info("Saving results...")
        
        # Training history
        pd.DataFrame(single_history).to_csv(
            os.path.join(self.save_dir, 'single_model_history.csv'), index=False
        )
        
        for hist in ensemble_history:
            pd.DataFrame(hist['history']).to_csv(
                os.path.join(self.save_dir, f'ensemble_model_{hist["model_idx"]}_history.csv'), index=False
            )
        
        # Metrics
        with open(os.path.join(self.save_dir, 'single_model_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(convert_to_serializable(single_metrics), f, indent=2)
        
        with open(os.path.join(self.save_dir, 'ensemble_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(convert_to_serializable(ensemble_metrics), f, indent=2)
        
        # Confusion matrices
        np.save(os.path.join(self.save_dir, 'single_cm.npy'), single_metrics['confusion_matrix'])
        np.save(os.path.join(self.save_dir, 'ensemble_cm.npy'), ensemble_metrics['confusion_matrix'])
        
        pd.DataFrame(
            single_metrics['confusion_matrix'], index=class_names, columns=class_names
        ).to_csv(os.path.join(self.save_dir, 'single_cm.csv'))
        
        pd.DataFrame(
            ensemble_metrics['confusion_matrix'], index=class_names, columns=class_names
        ).to_csv(os.path.join(self.save_dir, 'ensemble_cm.csv'))
        
        # Predictions
        predictions_df = pd.DataFrame({
            'true_label': y_test,
            'true_class': [class_names[i] for i in y_test],
            'single_pred': single_preds,
            'single_pred_class': [class_names[i] for i in single_preds],
            'ensemble_pred': ensemble_preds,
            'ensemble_pred_class': [class_names[i] for i in ensemble_preds],
            'single_correct': y_test == single_preds,
            'ensemble_correct': y_test == ensemble_preds
        })
        
        for i, name in enumerate(class_names):
            predictions_df[f'single_prob_{name}'] = single_probs[:, i]
            predictions_df[f'ensemble_prob_{name}'] = ensemble_probs[:, i]
        
        predictions_df.to_csv(os.path.join(self.save_dir, 'predictions.csv'), index=False)
        
        # ROC data
        roc_save = {
            'single': {
                name: {'fpr': data['fpr'].tolist(), 'tpr': data['tpr'].tolist(), 'auc': float(data['auc'])}
                for name, data in single_roc.items()
            },
            'ensemble': {
                name: {'fpr': data['fpr'].tolist(), 'tpr': data['tpr'].tolist(), 'auc': float(data['auc'])}
                for name, data in ensemble_roc.items()
            }
        }
        
        with open(os.path.join(self.save_dir, 'roc_data.json'), 'w', encoding='utf-8') as f:
            json.dump(roc_save, f, indent=2)
        
        # Classification reports
        with open(os.path.join(self.save_dir, 'single_classification_report.txt'), 'w', encoding='utf-8') as f:
            f.write("SINGLE MODEL CLASSIFICATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(classification_report(y_test, single_preds, target_names=class_names))
        
        with open(os.path.join(self.save_dir, 'ensemble_classification_report.txt'), 'w', encoding='utf-8') as f:
            f.write("ENSEMBLE MODEL CLASSIFICATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(classification_report(y_test, ensemble_preds, target_names=class_names))
        
        # Summary report
        self._save_summary_report(single_metrics, ensemble_metrics, class_names, training_times)
        
        # Configuration
        self.config.save(os.path.join(self.save_dir, 'config.json'))
        
        self.logger.info(f"All results saved to: {self.save_dir}")
    
    def _save_summary_report(
        self,
        single_metrics: Dict,
        ensemble_metrics: Dict,
        class_names: List[str],
        training_times: Dict[str, float]
    ):
        """Save comprehensive summary report."""
        report = f"""
{'='*80}
              COMPREHENSIVE EXPERIMENTAL RESULTS SUMMARY
              1D CNN + MF-DFA HYBRID MODEL FOR SLEEP DISORDER CLASSIFICATION
{'='*80}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*80}
1. DATASET INFORMATION
{'='*80}

Classes: {len(class_names)}
Class Names: {', '.join(class_names)}

{'='*80}
2. SINGLE MODEL RESULTS (TEST SET)
{'='*80}

Overall Metrics:
  • Accuracy: {single_metrics['accuracy']*100:.2f}%
  • Balanced Accuracy: {single_metrics['balanced_accuracy']*100:.2f}%
  • F1 (Weighted): {single_metrics['f1_weighted']*100:.2f}%
  • F1 (Macro): {single_metrics['f1_macro']*100:.2f}%
  • Cohen's Kappa: {single_metrics['cohen_kappa']:.4f}
  • MCC: {single_metrics['mcc']:.4f}

{'='*80}
3. ENSEMBLE MODEL RESULTS (TEST SET)
{'='*80}

Overall Metrics:
  • Accuracy: {ensemble_metrics['accuracy']*100:.2f}%
  • Balanced Accuracy: {ensemble_metrics['balanced_accuracy']*100:.2f}%
  • F1 (Weighted): {ensemble_metrics['f1_weighted']*100:.2f}%
  • F1 (Macro): {ensemble_metrics['f1_macro']*100:.2f}%
  • Cohen's Kappa: {ensemble_metrics['cohen_kappa']:.4f}
  • MCC: {ensemble_metrics['mcc']:.4f}

{'='*80}
4. IMPROVEMENT (ENSEMBLE vs SINGLE)
{'='*80}

  • Accuracy: {(ensemble_metrics['accuracy']-single_metrics['accuracy'])*100:+.2f}%
  • Balanced Accuracy: {(ensemble_metrics['balanced_accuracy']-single_metrics['balanced_accuracy'])*100:+.2f}%
  • F1 (Weighted): {(ensemble_metrics['f1_weighted']-single_metrics['f1_weighted'])*100:+.2f}%

{'='*80}
5. TRAINING TIME
{'='*80}

  • Single Model: {training_times['single']:.1f} minutes
  • Ensemble: {training_times['ensemble']:.1f} minutes
  • Total: {training_times['single'] + training_times['ensemble']:.1f} minutes

{'='*80}
        """
        
        with open(os.path.join(self.save_dir, 'summary_report.txt'), 'w', encoding='utf-8') as f:
            f.write(report)

# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

class Experiment:
    """Main experiment orchestrator."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.logger = setup_logging(config.save_dir)
        
        # Log system info
        self.logger.info("=" * 60)
        self.logger.info("GPU-ACCELERATED 1D CNN + MF-DFA HYBRID MODEL")
        self.logger.info("=" * 60)
        
        device_info = get_device_info()
        self.logger.info(f"PyTorch: {device_info['pytorch_version']}")
        self.logger.info(f"CUDA Available: {device_info['cuda_available']}")
        if device_info['cuda_available']:
            self.logger.info(f"GPU: {device_info['gpu_name']} ({device_info['gpu_memory_gb']:.1f} GB)")
        
        set_seed(config.seed)
    
    def run(self):
        """Run the complete experiment."""
        # Load data
        self.logger.info("\n" + "=" * 60)
        self.logger.info("LOADING DATA")
        self.logger.info("=" * 60)
        
        all_data, class_names = DataLoader_.load_all_data(
            self.config.data_dir, self.config.file_class_map, self.logger
        )
        
        if len(class_names) < 2:
            self.logger.warning("Less than 2 classes found, creating synthetic class")
            existing = class_names[0]
            synthetic = all_data[existing] + np.random.randn(*all_data[existing].shape) * 0.5
            all_data['Synthetic'] = synthetic.astype(np.float32)
            class_names.append('Synthetic')
        
        num_classes = len(class_names)
        signal_length = list(all_data.values())[0].shape[1]
        
        self.logger.info(f"Classes: {num_classes}")
        self.logger.info(f"Signal length: {signal_length}")
        
        # Feature extraction
        self.logger.info("\n" + "=" * 60)
        self.logger.info("FEATURE EXTRACTION")
        self.logger.info("=" * 60)
        
        extractor = CombinedFeatureExtractor(self.config)
        self.logger.info(f"Feature dimension: {extractor.n_features}")
        
        X_signals, X_features, y = DataLoader_.preprocess_and_extract(
            all_data, class_names, extractor,
            self.config.samples_per_class, self.config.batch_extract, self.logger
        )
        
                # Normalize features
        scaler = RobustScaler()
        X_features_scaled = scaler.fit_transform(X_features)
        X_features_scaled = np.clip(X_features_scaled, -5, 5).astype(np.float32)
        
        feature_dim = X_features_scaled.shape[1]
        
        # Data splitting
        self.logger.info("\n" + "=" * 60)
        self.logger.info("DATA SPLITTING")
        self.logger.info("=" * 60)
        
        indices = np.arange(len(y))
        train_idx, temp_idx = train_test_split(
            indices, 
            test_size=(self.config.val_split + self.config.test_split),
            stratify=y, 
            random_state=self.config.seed
        )
        val_idx, test_idx = train_test_split(
            temp_idx, 
            test_size=0.5,
            stratify=y[temp_idx], 
            random_state=self.config.seed
        )
        
        X_signals_train, X_features_train, y_train = X_signals[train_idx], X_features_scaled[train_idx], y[train_idx]
        X_signals_val, X_features_val, y_val = X_signals[val_idx], X_features_scaled[val_idx], y[val_idx]
        X_signals_test, X_features_test, y_test = X_signals[test_idx], X_features_scaled[test_idx], y[test_idx]
        
        self.logger.info(f"Train: {len(y_train)} ({len(y_train)/len(y)*100:.1f}%)")
        self.logger.info(f"Validation: {len(y_val)} ({len(y_val)/len(y)*100:.1f}%)")
        self.logger.info(f"Test: {len(y_test)} ({len(y_test)/len(y)*100:.1f}%)")
        
        # Create datasets and loaders
        self.logger.info("\n" + "=" * 60)
        self.logger.info("CREATING DATASETS")
        self.logger.info("=" * 60)
        
        train_dataset = HybridDataset(X_signals_train, X_features_train, y_train, augment=True)
        val_dataset = HybridDataset(X_signals_val, X_features_val, y_val, augment=False)
        test_dataset = HybridDataset(X_signals_test, X_features_test, y_test, augment=False)
        
        # Weighted sampler for class imbalance
        class_counts = np.bincount(y_train)
        sample_weights = 1.0 / class_counts[y_train]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size,
            sampler=sampler, 
            drop_last=True,
            collate_fn=mixup_collate_fn, 
            num_workers=0, 
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config.batch_size * 2,
            shuffle=False, 
            num_workers=0, 
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config.batch_size * 2,
            shuffle=False, 
            num_workers=0, 
            pin_memory=True
        )
        
        self.logger.info(f"Train batches: {len(train_loader)}")
        self.logger.info(f"Validation batches: {len(val_loader)}")
        self.logger.info(f"Test batches: {len(test_loader)}")
        
        # Initialize components
        metrics_calculator = MetricsCalculator(class_names, num_classes)
        trainer = Trainer(self.config, self.logger, metrics_calculator)
        visualizer = Visualizer(self.config, class_names)
        saver = ResultsSaver(self.config, self.logger)
        
        # Create model
        self.logger.info("\n" + "=" * 60)
        self.logger.info("MODEL ARCHITECTURE")
        self.logger.info("=" * 60)
        
        model = HybridModel(
            signal_length=signal_length,
            feature_dim=feature_dim,
            n_classes=num_classes,
            cnn_channels=self.config.cnn_channels,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout
        ).to(self.config.device)
        
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"CNN Channels: {self.config.cnn_channels}")
        self.logger.info(f"Feature Dimension: {feature_dim}")
        self.logger.info(f"Number of Classes: {num_classes}")
        self.logger.info(f"Total Parameters: {n_params:,}")
        
        # Train single model
        self.logger.info("\n" + "=" * 60)
        self.logger.info("TRAINING SINGLE MODEL")
        self.logger.info("=" * 60)
        
        with Timer("Single Model Training") as single_timer:
            model, single_history, best_single = trainer.train_single_model(
                model, train_loader, val_loader, test_loader
            )
        
        self.logger.info(f"Single model training completed in {single_timer.minutes:.1f} minutes")
        
        # Evaluate single model
        self.logger.info("\nEvaluating single model...")
        single_results = trainer.evaluate(model, test_loader, 
                                          FocalLoss(n_classes=num_classes), 
                                          compute_full=True)
        single_test_metrics = single_results['full_metrics']
        single_roc = single_results['roc_curves']
        single_pr = single_results['pr_curves']
        
        self.logger.info(f"Single Model Test - Acc: {single_test_metrics['accuracy']*100:.2f}%, "
                        f"Bal: {single_test_metrics['balanced_accuracy']*100:.2f}%")
        
        # Train ensemble
        self.logger.info("\n" + "=" * 60)
        self.logger.info("TRAINING ENSEMBLE")
        self.logger.info("=" * 60)
        
        with Timer("Ensemble Training") as ensemble_timer:
            ensemble_history, ensemble_probs_test, ensemble_probs_val = trainer.train_ensemble(
                X_signals, X_features_scaled, y,
                test_loader, val_loader,
                signal_length, feature_dim, num_classes
            )
        
        self.logger.info(f"Ensemble training completed in {ensemble_timer.minutes:.1f} minutes")
        
        # Evaluate ensemble
        ensemble_preds_test = np.argmax(ensemble_probs_test, axis=1)
        ensemble_preds_val = np.argmax(ensemble_probs_val, axis=1)
        
        ensemble_test_metrics = metrics_calculator.compute_all_metrics(
            y_test, ensemble_preds_test, ensemble_probs_test
        )
        ensemble_val_metrics = metrics_calculator.compute_all_metrics(
            y_val, ensemble_preds_val, ensemble_probs_val
        )
        ensemble_roc = metrics_calculator.compute_roc_curves(y_test, ensemble_probs_test)
        ensemble_pr = metrics_calculator.compute_pr_curves(y_test, ensemble_probs_test)
        
        self.logger.info(f"Ensemble Test - Acc: {ensemble_test_metrics['accuracy']*100:.2f}%, "
                        f"Bal: {ensemble_test_metrics['balanced_accuracy']*100:.2f}%")
        
        # Generate visualizations
        self.logger.info("\n" + "=" * 60)
        self.logger.info("GENERATING VISUALIZATIONS")
        self.logger.info("=" * 60)
        
        plots = visualizer.generate_all_plots(
            single_history, ensemble_history,
            single_test_metrics, ensemble_test_metrics,
            single_roc, ensemble_roc
        )
        
        for plot in plots:
            self.logger.info(f"  ✓ Saved: {os.path.basename(plot)}")
        
        # Generate additional detailed plots
        self._generate_additional_plots(
            visualizer, single_history, ensemble_history,
            single_test_metrics, ensemble_test_metrics,
            single_roc, ensemble_roc, single_pr, ensemble_pr,
            class_names
        )
        
        # Save all results
        self.logger.info("\n" + "=" * 60)
        self.logger.info("SAVING RESULTS")
        self.logger.info("=" * 60)
        
        training_times = {
            'single': single_timer.minutes,
            'ensemble': ensemble_timer.minutes
        }
        
        saver.save_all(
            single_history, ensemble_history,
            single_test_metrics, ensemble_test_metrics,
            single_roc, ensemble_roc,
            y_test,
            single_results['preds'], ensemble_preds_test,
            single_results['probs'], ensemble_probs_test,
            class_names, training_times
        )
        
        # Print final summary
        self._print_final_summary(
            single_test_metrics, ensemble_test_metrics,
            class_names, training_times
        )
        
        return {
            'single_metrics': single_test_metrics,
            'ensemble_metrics': ensemble_test_metrics,
            'single_history': single_history,
            'ensemble_history': ensemble_history,
            'class_names': class_names,
            'training_times': training_times
        }
    
    def _generate_additional_plots(
        self,
        visualizer: Visualizer,
        single_history: Dict,
        ensemble_history: List[Dict],
        single_metrics: Dict,
        ensemble_metrics: Dict,
        single_roc: Dict,
        ensemble_roc: Dict,
        single_pr: Dict,
        ensemble_pr: Dict,
        class_names: List[str]
    ):
        """Generate additional detailed visualization plots."""
        
        # Detailed confusion matrices
        self._plot_detailed_confusion_matrix(
            single_metrics['confusion_matrix'], 
            class_names,
            'Single Model',
            os.path.join(self.config.save_dir, 'single_cm_detailed.png')
        )
        
        self._plot_detailed_confusion_matrix(
            ensemble_metrics['confusion_matrix'],
            class_names,
            'Ensemble Model',
            os.path.join(self.config.save_dir, 'ensemble_cm_detailed.png')
        )
        
        # Detailed ROC curves
        self._plot_detailed_roc(
            single_roc, class_names,
            'Single Model',
            os.path.join(self.config.save_dir, 'single_roc_detailed.png')
        )
        
        self._plot_detailed_roc(
            ensemble_roc, class_names,
            'Ensemble Model',
            os.path.join(self.config.save_dir, 'ensemble_roc_detailed.png')
        )
        
        # Precision-Recall curves
        self._plot_pr_curves(
            single_pr, class_names,
            'Single Model',
            os.path.join(self.config.save_dir, 'single_pr_curves.png')
        )
        
        self._plot_pr_curves(
            ensemble_pr, class_names,
            'Ensemble Model',
            os.path.join(self.config.save_dir, 'ensemble_pr_curves.png')
        )
        
        # Learning curves comparison
        self._plot_learning_curves_comparison(
            single_history, ensemble_history,
            os.path.join(self.config.save_dir, 'learning_curves_comparison.png')
        )
        
        # Comprehensive summary plot
        self._plot_comprehensive_summary(
            single_metrics, ensemble_metrics, class_names,
            os.path.join(self.config.save_dir, 'comprehensive_summary.png')
        )
    
    def _plot_detailed_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        title: str,
        save_path: str
    ):
        """Plot detailed confusion matrix with counts and percentages."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle(f'{title} - Detailed Confusion Matrix', fontsize=14, fontweight='bold')
        
        # Raw counts
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=axes[0],
            cbar_kws={'label': 'Count'}
        )
        axes[0].set_title('Raw Counts')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('True')
        
        # Percentages
        cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8) * 100
        sns.heatmap(
            cm_norm, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=axes[1],
            vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'}
        )
        axes[1].set_title('Row-Normalized (Recall %)')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_detailed_roc(
        self,
        roc_data: Dict,
        class_names: List[str],
        title: str,
        save_path: str
    ):
        """Plot detailed ROC curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'{title} - ROC Curves Analysis', fontsize=14, fontweight='bold')
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(class_names)))
        
        # Per-class ROC
        for i, (name, color) in enumerate(zip(class_names, colors)):
            if name in roc_data:
                axes[0].plot(
                    roc_data[name]['fpr'], roc_data[name]['tpr'],
                    color=color, linewidth=2, alpha=0.8,
                    label=f'{name} (AUC={roc_data[name]["auc"]:.3f})'
                )
        
        axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
        axes[0].set_xlim([0.0, 1.0])
        axes[0].set_ylim([0.0, 1.05])
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('Per-Class ROC Curves')
        axes[0].legend(loc='lower right', fontsize=9)
        axes[0].grid(True, alpha=0.3)
        
        # Micro/Macro average
        axes[1].plot(
            roc_data['micro']['fpr'], roc_data['micro']['tpr'],
            'b-', linewidth=3, label=f'Micro-average (AUC={roc_data["micro"]["auc"]:.3f})'
        )
        axes[1].plot(
            roc_data['macro']['fpr'], roc_data['macro']['tpr'],
            'r-', linewidth=3, label=f'Macro-average (AUC={roc_data["macro"]["auc"]:.3f})'
        )
        
        # Add faded per-class curves
        for i, (name, color) in enumerate(zip(class_names, colors)):
            if name in roc_data:
                axes[1].plot(
                    roc_data[name]['fpr'], roc_data[name]['tpr'],
                    color=color, linewidth=1, alpha=0.3
                )
        
        axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        axes[1].fill_between(roc_data['micro']['fpr'], roc_data['micro']['tpr'], alpha=0.1, color='blue')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('Micro/Macro Average ROC')
        axes[1].legend(loc='lower right')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_pr_curves(
        self,
        pr_data: Dict,
        class_names: List[str],
        title: str,
        save_path: str
    ):
        """Plot Precision-Recall curves."""
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        fig.suptitle(f'{title} - Precision-Recall Curves', fontsize=14, fontweight='bold')
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(class_names)))
        
        for i, (name, color) in enumerate(zip(class_names, colors)):
            if name in pr_data:
                ax.plot(
                    pr_data[name]['recall'], pr_data[name]['precision'],
                    color=color, linewidth=2,
                    label=f'{name} (AP={pr_data[name]["ap"]:.3f})'
                )
        
        avg_ap = np.mean([pr_data[name]['ap'] for name in class_names if name in pr_data])
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'Average Precision: {avg_ap:.3f}')
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_learning_curves_comparison(
        self,
        single_history: Dict,
        ensemble_history: List[Dict],
        save_path: str
    ):
        """Plot learning curves comparison."""
        fig = plt.figure(figsize=(18, 12))
        fig.suptitle('Learning Curves: Single Model vs Ensemble', fontsize=14, fontweight='bold')
        
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Single model curves
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(single_history['epoch'], single_history['train_loss'], 'b-', label='Train', linewidth=2)
        ax1.plot(single_history['epoch'], single_history['val_loss'], 'g-', label='Val', linewidth=2)
        ax1.plot(single_history['epoch'], single_history['test_loss'], 'r--', label='Test', linewidth=2, alpha=0.7)
        ax1.set_title('Single Model: Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(single_history['epoch'], single_history['train_acc'], 'b-', label='Train', linewidth=2)
        ax2.plot(single_history['epoch'], single_history['val_acc'], 'g-', label='Val', linewidth=2)
        ax2.plot(single_history['epoch'], single_history['test_acc'], 'r--', label='Test', linewidth=2, alpha=0.7)
        ax2.axhline(0.9, color='gold', linestyle=':', linewidth=2, label='90%')
        ax2.set_title('Single Model: Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(single_history['epoch'], single_history['val_bal_acc'], 'g-', label='Val Bal', linewidth=2)
        ax3.plot(single_history['epoch'], single_history['test_bal_acc'], 'r--', label='Test Bal', linewidth=2, alpha=0.7)
        ax3.plot(single_history['epoch'], single_history['val_f1'], 'purple', label='Val F1', linewidth=2)
        ax3.axhline(0.9, color='gold', linestyle=':', linewidth=2)
        ax3.set_title('Single Model: Balanced Acc & F1')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Score')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1.05])
        
        # Ensemble model curves
        ax4 = fig.add_subplot(gs[1, 0])
        for hist in ensemble_history:
            ax4.plot(hist['history']['epoch'], hist['history']['train_loss'], 
                    alpha=0.7, linewidth=1.5, label=f'Model {hist["model_idx"]}')
        ax4.set_title('Ensemble: Training Loss')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss')
        ax4.legend(fontsize=7)
        ax4.grid(True, alpha=0.3)
        
        ax5 = fig.add_subplot(gs[1, 1])
        for hist in ensemble_history:
            ax5.plot(hist['history']['epoch'], hist['history']['val_acc'], 
                    alpha=0.7, linewidth=1.5, label=f'Model {hist["model_idx"]}')
        ax5.axhline(0.9, color='gold', linestyle=':', linewidth=2)
        ax5.set_title('Ensemble: Validation Accuracy')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Accuracy')
        ax5.legend(fontsize=7)
        ax5.grid(True, alpha=0.3)
        ax5.set_ylim([0, 1.05])
        
        ax6 = fig.add_subplot(gs[1, 2])
        for hist in ensemble_history:
            ax6.plot(hist['history']['epoch'], hist['history']['val_bal_acc'], 
                    alpha=0.7, linewidth=1.5, label=f'Model {hist["model_idx"]}')
        ax6.axhline(0.9, color='gold', linestyle=':', linewidth=2)
        ax6.set_title('Ensemble: Val Balanced Accuracy')
        ax6.set_xlabel('Epoch')
        ax6.set_ylabel('Balanced Accuracy')
        ax6.legend(fontsize=7)
        ax6.grid(True, alpha=0.3)
        ax6.set_ylim([0, 1.05])
        
        # Summary bars
        ax7 = fig.add_subplot(gs[2, 0])
        model_names = ['Single'] + [f'Ens{i+1}' for i in range(len(ensemble_history))]
        best_val_accs = [max(single_history['val_acc'])] + [h['best_val_acc'] for h in ensemble_history]
        colors_bar = ['steelblue'] + ['seagreen'] * len(ensemble_history)
        
        bars = ax7.bar(model_names, best_val_accs, color=colors_bar, edgecolor='black')
        ax7.axhline(0.9, color='gold', linestyle='--', linewidth=2)
        ax7.set_title('Best Validation Accuracy')
        ax7.set_ylabel('Accuracy')
        ax7.set_ylim([0, 1.1])
        ax7.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height*100:.1f}%', ha='center', va='bottom', fontsize=8)
        
        ax8 = fig.add_subplot(gs[2, 1])
        best_bal_accs = [max(single_history['val_bal_acc'])] + [h['best_val_bal_acc'] for h in ensemble_history]
        bars = ax8.bar(model_names, best_bal_accs, color=colors_bar, edgecolor='black')
        ax8.axhline(0.9, color='gold', linestyle='--', linewidth=2)
        ax8.set_title('Best Balanced Accuracy')
        ax8.set_ylabel('Balanced Accuracy')
        ax8.set_ylim([0, 1.1])
        ax8.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax8.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height*100:.1f}%', ha='center', va='bottom', fontsize=8)
        
        # Summary text
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.axis('off')
        summary_text = f"""
Training Summary
================

Single Model:
• Epochs: {len(single_history['epoch'])}
• Best Val Acc: {max(single_history['val_acc'])*100:.2f}%
• Best Val Bal: {max(single_history['val_bal_acc'])*100:.2f}%

Ensemble Models: {len(ensemble_history)}
• Avg Best Acc: {np.mean([h['best_val_acc'] for h in ensemble_history])*100:.2f}%
• Avg Best Bal: {np.mean([h['best_val_bal_acc'] for h in ensemble_history])*100:.2f}%
        """
        ax9.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                verticalalignment='center', 
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_comprehensive_summary(
        self,
        single_metrics: Dict,
        ensemble_metrics: Dict,
        class_names: List[str],
        save_path: str
    ):
        """Plot comprehensive summary of all metrics."""
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle('Comprehensive Model Evaluation Summary', fontsize=16, fontweight='bold')
        
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Main metrics comparison
        ax1 = fig.add_subplot(gs[0, 0])
        metrics_names = ['Accuracy', 'Balanced\nAcc', 'F1\n(Weighted)', 'F1\n(Macro)']
        single_vals = [single_metrics['accuracy'], single_metrics['balanced_accuracy'],
                       single_metrics['f1_weighted'], single_metrics['f1_macro']]
        ensemble_vals = [ensemble_metrics['accuracy'], ensemble_metrics['balanced_accuracy'],
                        ensemble_metrics['f1_weighted'], ensemble_metrics['f1_macro']]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        ax1.bar(x - width/2, single_vals, width, label='Single', color='steelblue', edgecolor='black')
        ax1.bar(x + width/2, ensemble_vals, width, label='Ensemble', color='seagreen', edgecolor='black')
        ax1.axhline(0.9, color='gold', linestyle='--', linewidth=2, alpha=0.7)
        ax1.set_ylabel('Score')
        ax1.set_title('Main Metrics')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics_names, fontsize=8)
        ax1.legend(fontsize=8)
        ax1.set_ylim([0, 1.1])
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Additional metrics
        ax2 = fig.add_subplot(gs[0, 1])
        add_metrics = ['Precision', 'Recall', 'Kappa', 'MCC']
        single_add = [single_metrics['precision_weighted'], single_metrics['recall_weighted'],
                      single_metrics['cohen_kappa'], (single_metrics['mcc'] + 1) / 2]
        ensemble_add = [ensemble_metrics['precision_weighted'], ensemble_metrics['recall_weighted'],
                       ensemble_metrics['cohen_kappa'], (ensemble_metrics['mcc'] + 1) / 2]
        
        x = np.arange(len(add_metrics))
        ax2.bar(x - width/2, single_add, width, label='Single', color='steelblue', edgecolor='black')
        ax2.bar(x + width/2, ensemble_add, width, label='Ensemble', color='seagreen', edgecolor='black')
        ax2.set_ylabel('Score')
        ax2.set_title('Additional Metrics')
        ax2.set_xticks(x)
        ax2.set_xticklabels(add_metrics, fontsize=8)
        ax2.legend(fontsize=8)
        ax2.set_ylim([0, 1.1])
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Single confusion matrix
        ax3 = fig.add_subplot(gs[0, 2])
        cm_single = single_metrics['confusion_matrix']
        cm_single_norm = cm_single / (cm_single.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_single_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax3,
                    vmin=0, vmax=1, cbar=False, annot_kws={'size': 7})
        ax3.set_title(f'Single CM\n(Acc: {single_metrics["accuracy"]*100:.1f}%)', fontsize=10)
        ax3.tick_params(axis='both', labelsize=7)
        
        # Ensemble confusion matrix
        ax4 = fig.add_subplot(gs[0, 3])
        cm_ensemble = ensemble_metrics['confusion_matrix']
        cm_ensemble_norm = cm_ensemble / (cm_ensemble.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_ensemble_norm, annot=True, fmt='.2f', cmap='Greens',
                    xticklabels=class_names, yticklabels=class_names, ax=ax4,
                    vmin=0, vmax=1, cbar=False, annot_kws={'size': 7})
        ax4.set_title(f'Ensemble CM\n(Acc: {ensemble_metrics["accuracy"]*100:.1f}%)', fontsize=10)
        ax4.tick_params(axis='both', labelsize=7)
        
        # Per-class metrics
        x = np.arange(len(class_names))
        
        ax5 = fig.add_subplot(gs[1, 0])
        single_prec = [single_metrics['per_class'].get(n, {}).get('precision', 0) for n in class_names]
        ensemble_prec = [ensemble_metrics['per_class'].get(n, {}).get('precision', 0) for n in class_names]
        ax5.bar(x - width/2, single_prec, width, label='Single', color='steelblue')
        ax5.bar(x + width/2, ensemble_prec, width, label='Ensemble', color='seagreen')
        ax5.axhline(0.9, color='gold', linestyle='--', linewidth=1.5)
        ax5.set_ylabel('Precision')
        ax5.set_title('Per-Class Precision')
        ax5.set_xticks(x)
        ax5.set_xticklabels(class_names, rotation=45, ha='right', fontsize=7)
        ax5.legend(fontsize=7)
        ax5.set_ylim([0, 1.1])
        ax5.grid(True, alpha=0.3, axis='y')
        
        ax6 = fig.add_subplot(gs[1, 1])
        single_rec = [single_metrics['per_class'].get(n, {}).get('recall', 0) for n in class_names]
        ensemble_rec = [ensemble_metrics['per_class'].get(n, {}).get('recall', 0) for n in class_names]
        ax6.bar(x - width/2, single_rec, width, label='Single', color='steelblue')
        ax6.bar(x + width/2, ensemble_rec, width, label='Ensemble', color='seagreen')
        ax6.axhline(0.9, color='gold', linestyle='--', linewidth=1.5)
        ax6.set_ylabel('Recall')
        ax6.set_title('Per-Class Recall')
        ax6.set_xticks(x)
        ax6.set_xticklabels(class_names, rotation=45, ha='right', fontsize=7)
        ax6.legend(fontsize=7)
        ax6.set_ylim([0, 1.1])
        ax6.grid(True, alpha=0.3, axis='y')
        
        ax7 = fig.add_subplot(gs[1, 2])
        single_f1 = [single_metrics['per_class'].get(n, {}).get('f1', 0) for n in class_names]
        ensemble_f1 = [ensemble_metrics['per_class'].get(n, {}).get('f1', 0) for n in class_names]
        ax7.bar(x - width/2, single_f1, width, label='Single', color='steelblue')
        ax7.bar(x + width/2, ensemble_f1, width, label='Ensemble', color='seagreen')
        ax7.axhline(0.9, color='gold', linestyle='--', linewidth=1.5)
        ax7.set_ylabel('F1 Score')
        ax7.set_title('Per-Class F1')
        ax7.set_xticks(x)
        ax7.set_xticklabels(class_names, rotation=45, ha='right', fontsize=7)
        ax7.legend(fontsize=7)
        ax7.set_ylim([0, 1.1])
        ax7.grid(True, alpha=0.3, axis='y')
        
        # ROC-AUC comparison
        ax8 = fig.add_subplot(gs[1, 3])
        if 'roc_auc_ovr' in single_metrics:
            roc_names = ['OVR', 'OVO']
            single_roc = [single_metrics.get('roc_auc_ovr', 0), single_metrics.get('roc_auc_ovo', 0)]
            ensemble_roc = [ensemble_metrics.get('roc_auc_ovr', 0), ensemble_metrics.get('roc_auc_ovo', 0)]
        else:
            roc_names = ['AUC']
            single_roc = [single_metrics.get('roc_auc', 0)]
            ensemble_roc = [ensemble_metrics.get('roc_auc', 0)]
        
        x_roc = np.arange(len(roc_names))
        ax8.bar(x_roc - width/2, single_roc, width, label='Single', color='steelblue')
        ax8.bar(x_roc + width/2, ensemble_roc, width, label='Ensemble', color='seagreen')
        ax8.axhline(0.9, color='gold', linestyle='--', linewidth=1.5)
        ax8.set_ylabel('AUC')
        ax8.set_title('ROC-AUC')
        ax8.set_xticks(x_roc)
        ax8.set_xticklabels(roc_names)
        ax8.legend(fontsize=8)
        ax8.set_ylim([0, 1.1])
        ax8.grid(True, alpha=0.3, axis='y')
        
        # Improvement analysis
        ax9 = fig.add_subplot(gs[2, 0:2])
        imp_metrics = ['Accuracy', 'Balanced', 'F1 (W)', 'F1 (M)', 'Precision', 'Recall', 'Kappa']
        single_all = [single_metrics['accuracy'], single_metrics['balanced_accuracy'],
                      single_metrics['f1_weighted'], single_metrics['f1_macro'],
                      single_metrics['precision_weighted'], single_metrics['recall_weighted'],
                      single_metrics['cohen_kappa']]
        ensemble_all = [ensemble_metrics['accuracy'], ensemble_metrics['balanced_accuracy'],
                       ensemble_metrics['f1_weighted'], ensemble_metrics['f1_macro'],
                       ensemble_metrics['precision_weighted'], ensemble_metrics['recall_weighted'],
                       ensemble_metrics['cohen_kappa']]
        
        improvements = [(e - s) * 100 for s, e in zip(single_all, ensemble_all)]
        colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
        
        x_imp = np.arange(len(imp_metrics))
        bars = ax9.bar(x_imp, improvements, color=colors_imp, edgecolor='black', alpha=0.7)
        ax9.axhline(0, color='black', linewidth=1)
        ax9.set_ylabel('Improvement (%)')
        ax9.set_title('Ensemble Improvement over Single Model')
        ax9.set_xticks(x_imp)
        ax9.set_xticklabels(imp_metrics, rotation=45, ha='right')
        ax9.grid(True, alpha=0.3, axis='y')
        
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            ax9.text(bar.get_x() + bar.get_width()/2., height + (0.3 if height >= 0 else -0.3),
                    f'{imp:+.2f}%', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
        
        # Summary text
        ax10 = fig.add_subplot(gs[2, 2:4])
        ax10.axis('off')
        
        summary_text = f"""
╔═══════════════════════════════════════════════════════════════╗
║                    FINAL EVALUATION SUMMARY                   ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║  SINGLE MODEL (Test Set):                                     ║
║    • Accuracy:        {single_metrics['accuracy']*100:>6.2f}%                            ║
║    • Balanced Acc:    {single_metrics['balanced_accuracy']*100:>6.2f}%                            ║
║    • F1 (Weighted):   {single_metrics['f1_weighted']*100:>6.2f}%                            ║
║    • Cohen's Kappa:   {single_metrics['cohen_kappa']:>6.4f}                              ║
║                                                               ║
║  ENSEMBLE MODEL (Test Set):                                   ║
║    • Accuracy:        {ensemble_metrics['accuracy']*100:>6.2f}%                            ║
║    • Balanced Acc:    {ensemble_metrics['balanced_accuracy']*100:>6.2f}%                            ║
║    • F1 (Weighted):   {ensemble_metrics['f1_weighted']*100:>6.2f}%                            ║
║    • Cohen's Kappa:   {ensemble_metrics['cohen_kappa']:>6.4f}                              ║
║                                                               ║
║  IMPROVEMENT:                                                 ║
║    • Accuracy:        {(ensemble_metrics['accuracy']-single_metrics['accuracy'])*100:>+5.2f}%                             ║
║    • Balanced Acc:    {(ensemble_metrics['balanced_accuracy']-single_metrics['balanced_accuracy'])*100:>+5.2f}%                             ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
        """
        
        ax10.text(0.05, 0.5, summary_text, fontsize=9, family='monospace',
                  verticalalignment='center',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _print_final_summary(
        self,
        single_metrics: Dict,
        ensemble_metrics: Dict,
        class_names: List[str],
        training_times: Dict[str, float]
    ):
        """Print final summary to console."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("FINAL SUMMARY")
        self.logger.info("=" * 80)
        
        print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    EXPERIMENT COMPLETED SUCCESSFULLY!                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  📊 SINGLE MODEL (TEST SET):                                                 ║
║     ├─ Accuracy:         {single_metrics['accuracy']*100:>6.2f}%                                      ║
║     ├─ Balanced Accuracy:{single_metrics['balanced_accuracy']*100:>6.2f}%                                      ║
║     ├─ F1 (Weighted):    {single_metrics['f1_weighted']*100:>6.2f}%                                      ║
║     ├─ Cohen's Kappa:    {single_metrics['cohen_kappa']:>6.4f}                                        ║
║     └─ MCC:              {single_metrics['mcc']:>6.4f}                                        ║
║                                                                              ║
║  🎯 ENSEMBLE MODEL (TEST SET):                                               ║
║     ├─ Accuracy:         {ensemble_metrics['accuracy']*100:>6.2f}%                                      ║
║     ├─ Balanced Accuracy:{ensemble_metrics['balanced_accuracy']*100:>6.2f}%                                      ║
║     ├─ F1 (Weighted):    {ensemble_metrics['f1_weighted']*100:>6.2f}%                                      ║
║     ├─ Cohen's Kappa:    {ensemble_metrics['cohen_kappa']:>6.4f}                                        ║
║     └─ MCC:              {ensemble_metrics['mcc']:>6.4f}                                        ║
║                                                                              ║
║  📈 IMPROVEMENT (Ensemble over Single):                                      ║
║     ├─ Accuracy:         {(ensemble_metrics['accuracy']-single_metrics['accuracy'])*100:>+5.2f}%                                       ║
║     └─ Balanced Accuracy:{(ensemble_metrics['balanced_accuracy']-single_metrics['balanced_accuracy'])*100:>+5.2f}%                                       ║
║                                                                              ║
║  ⏱️  TRAINING TIME:                                                          ║
║     ├─ Single Model:     {training_times['single']:>6.1f} minutes                                  ║
║     ├─ Ensemble:         {training_times['ensemble']:>6.1f} minutes                                  ║
║     └─ Total:            {training_times['single'] + training_times['ensemble']:>6.1f} minutes                                  ║
║                                                                              ║
║  📁 Results saved to: {self.config.save_dir:<50} ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
        """)
        
        # Per-class summary
        print("\n📋 PER-CLASS PERFORMANCE (TEST SET):")
        print("-" * 80)
        print(f"{'Class':<15} | {'Single Precision':>16} | {'Single Recall':>13} | {'Ensemble Precision':>18} | {'Ensemble Recall':>15}")
        print("-" * 80)
        
        for name in class_names:
            if name in single_metrics['per_class'] and name in ensemble_metrics['per_class']:
                s_prec = single_metrics['per_class'][name]['precision'] * 100
                s_rec = single_metrics['per_class'][name]['recall'] * 100
                e_prec = ensemble_metrics['per_class'][name]['precision'] * 100
                e_rec = ensemble_metrics['per_class'][name]['recall'] * 100
                print(f"{name:<15} | {s_prec:>15.1f}% | {s_rec:>12.1f}% | {e_prec:>17.1f}% | {e_rec:>14.1f}%")
        
        print("-" * 80)
        
        # List generated files
        print("\n📁 GENERATED FILES:")
        print("-" * 80)
        
        all_files = sorted(os.listdir(self.config.save_dir))
        for f in all_files:
            filepath = os.path.join(self.config.save_dir, f)
            size = os.path.getsize(filepath)
            if size > 1024 * 1024:
                size_str = f"{size / (1024*1024):.1f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size} B"
            print(f"   {f:<50} {size_str:>10}")
        
        print("-" * 80)
        print(f"\n✅ All results saved to: {self.config.save_dir}")
        print("=" * 80)
        print("🎉 EXPERIMENT COMPLETED!")
        print("=" * 80)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    """Run the original experiment with configurable input and output paths."""
    parser = argparse.ArgumentParser(description="Train the EEG sleep disorder models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Directory containing the seven prepared EEG CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eeg-experiment"),
                        help="Directory for generated results and checkpoints.")
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        parser.error(f"Data directory does not exist: {args.data_dir}")

    prefixes = ("bal_healthy", "bal_ins", "bal_narco", "bal_nfle", "bal_plm", "bal_rbd", "bal_sdb")
    csv_names = [file.name.lower() for file in args.data_dir.iterdir()
                 if file.is_file() and file.name.endswith(".csv")]
    for prefix in prefixes:
        matches = [name for name in csv_names if name.startswith(prefix)]
        if len(matches) != 1:
            parser.error(f"Expected one CSV starting with {prefix} in {args.data_dir}; found {len(matches)}.")

    config = ExperimentConfig(data_dir=str(args.data_dir), save_dir=str(args.output_dir))
    return Experiment(config).run()


if __name__ == "__main__":
    results = main()
