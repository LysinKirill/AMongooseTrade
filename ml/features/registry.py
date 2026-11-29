"""Versioned feature list shared between training and inference.

`FEATURE_LIST` is the single source of truth: `build_features` produces
exactly these columns (after `timestamp`), and the pipeline persists
`FEATURE_LIST_VERSION` in the model configuration so an inference-time
feature set can never silently drift from the training-time one.

Market-context features (index returns, relative strength, beta - group 6
of ml/docs/06) are intentionally deferred until index candles are stored
locally; see ml/docs/04-universe-selection.md.
"""

FEATURE_LIST_VERSION = 1

# Log-returns and momentum (windows are in candles ~= trading hours)
RETURNS_MOMENTUM_FEATURES = [
    'log_ret_1',
    'log_ret_4',
    'log_ret_12',
    'log_ret_24',
    'log_ret_48',
    'momentum_12',
    'momentum_24',
    'momentum_48',
    'momentum_72',
    'range_position_12',
    'range_position_24',
    'range_position_72',
]

VOLATILITY_FEATURES = [
    'realized_vol_12',
    'realized_vol_24',
    'realized_vol_72',
    'atr_pct_12',
    'atr_pct_24',
    'atr_pct_72',
    'vol_ratio_12_72',
]

VOLUME_FEATURES = [
    'rel_volume_24',
    'rel_volume_72',
    'volume_direction_corr_24',
    'volume_burst_6',
]

MICROSTRUCTURE_FEATURES = [
    'body_range_ratio',
    'close_position_in_range',
    'body_range_mean_24',
    'up_fraction_24',
    'up_fraction_72',
]

SESSION_FEATURES = [
    'hour_sin',
    'hour_cos',
    'day_of_week',
    'hours_to_session_close',
    'is_session_open_hour',
]

GAP_FEATURES = [
    'gap_pct',
    'gap_filled',
]

FEATURE_GROUPS = {
    'returns_momentum': RETURNS_MOMENTUM_FEATURES,
    'volatility': VOLATILITY_FEATURES,
    'volume': VOLUME_FEATURES,
    'microstructure': MICROSTRUCTURE_FEATURES,
    'session': SESSION_FEATURES,
    'gaps': GAP_FEATURES,
}

FEATURE_LIST: list[str] = [
    name for names in FEATURE_GROUPS.values() for name in names
]
