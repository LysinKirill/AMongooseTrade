"""CLI entry point for pipeline v2: python3 -m ml.training.run_training_v2.

Reads candles from the DB (see ml/data/backfill for filling it), trains a
CatBoost classifier on triple-barrier labels with walk-forward evaluation,
calibrates on val and persists the model with per-window metrics.
"""

import argparse
import asyncio
from datetime import datetime

from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel
from ml.training.TrainingPipelineV2 import V2TrainingConfig, TrainingPipelineV2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GBDT training pipeline v2")
    parser.add_argument('--instrument', required=True, help='instrument id, e.g. SBER')
    parser.add_argument('--name', default=None, help='model name (default: <instrument>-gbdt-<ts>)')
    parser.add_argument('--from', required=True, type=datetime.fromisoformat, dest='from_',
                        help='train period start, ISO date, naive UTC')
    parser.add_argument('--to', required=True, type=datetime.fromisoformat,
                        help='train period end, ISO date, naive UTC')
    parser.add_argument('--horizon-hours', type=int, default=24)
    parser.add_argument('--commission-pct', type=float, default=0.005)
    parser.add_argument('--barrier-pct', type=float, default=None,
                        help='default: 2 * commission')
    parser.add_argument('--train-window-days', type=int, default=180)
    parser.add_argument('--val-window-days', type=int, default=30)
    parser.add_argument('--test-window-days', type=int, default=30)
    parser.add_argument('--step-days', type=int, default=30)
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=0.03)
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    name = args.name or f"{args.instrument}-gbdt-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
    config = V2TrainingConfig(
        instrument_id=args.instrument,
        model_name=name,
        train_period_start_utc=args.from_,
        train_period_end_utc=args.to,
        horizon_hours=args.horizon_hours,
        commission_pct=args.commission_pct,
        barrier_pct=args.barrier_pct,
        train_window_days=args.train_window_days,
        val_window_days=args.val_window_days,
        test_window_days=args.test_window_days,
        step_days=args.step_days,
    )
    model_kind = GbdtModelKindModel(
        candle_interval=CandleIntervalModel.ONE_HOUR,
        depth=args.depth,
        learning_rate=args.learning_rate,
        iterations=args.iterations,
    )
    pipeline = TrainingPipelineV2(config, model_kind)
    result = await pipeline.run_pipeline()
    print(f"created model id={result.created_model_id}")


if __name__ == '__main__':
    asyncio.run(main())
