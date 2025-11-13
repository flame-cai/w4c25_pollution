import warnings
warnings.filterwarnings("ignore")
import numpy as np
from skimage.metrics import structural_similarity as ssim

def calculate_metrics(tgt: np.ndarray, pred: np.ndarray, prefix: str = "") -> dict:
    """
    Compute all metrics between target and prediction arrays.
    
    Parameters
    ----------
    tgt : np.ndarray
        Target (ground truth) array.
    pred : np.ndarray
        Predicted array (same shape as tgt).
    prefix : str, optional
        Prefix for metric names (e.g., 'aurora_tgt_pm2p5_').

    Returns
    -------
    metrics : dict
        Dictionary of computed metrics.
    """
    # Flatten arrays
    x_tgt = tgt.flatten()
    x_pred = pred.flatten()

    # Means
    tgt_mean = np.mean(x_tgt)
    pred_mean = np.mean(x_pred)

    # --- Basic error metrics ---
    diff = x_pred - x_tgt
    abs_diff = np.abs(diff)

    mse = np.mean(diff ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(abs_diff)
    bias = np.mean(diff)

    # --- SSIM metrics ---
    try:
        ssim_val = ssim(pred, tgt, data_range=tgt.max() - tgt.min())
    except Exception:
        ssim_val = np.nan
    ssim_err = 1 - ssim_val if not np.isnan(ssim_val) else np.nan

    # --- Normalized metrics ---
    nrmse = rmse / tgt_mean if tgt_mean != 0 else np.nan
    nmae = mae / tgt_mean if tgt_mean != 0 else np.nan

    # --- Collect results ---
    metrics = {
        f'{prefix}pred_mean': pred_mean,
        f'{prefix}mse': mse,
        f'{prefix}rmse': rmse,
        f'{prefix}mae': mae,
        f'{prefix}bias': bias,
        f'{prefix}ssim': ssim_val,
        f'{prefix}ssim_err': ssim_err,
        f'{prefix}nrmse': nrmse,
        f'{prefix}nmae': nmae
    }

    return metrics
