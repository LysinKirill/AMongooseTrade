# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

AMongooseTrade is a Python gRPC backend service for trading automation with ML modules. It provides gRPC APIs for user management, trading operations, model training/execution, and backtesting.

## Common Commands

```bash
# Run the gRPC server
python3 -m app.server

# Run database migrations
python3 -m migrations.migrate

# Regenerate Python gRPC classes from .proto files
python3 -m grpc_tools.protoc -I=externalClients/TInvestApi/proto --python_out=externalClients/TInvestApi/proto --grpc_python_out=externalClients/TInvestApi/proto externalClients/TInvestApi/proto/*.proto
python3 -m grpc_tools.protoc -I=app/proto --python_out=app/proto --grpc_python_out=app/proto app/proto/*.proto

# Start local PostgreSQL with Docker
docker-compose up -d db
```

## Environment Variables

Required for running the server:
- `JWT_SECRET` - Secret for JWT token signing
- `PYTHON_DB_USER` - PostgreSQL username
- `PYTHON_DB_PASSWORD` - PostgreSQL password
- `PYTHON_DB_HOST` - PostgreSQL host
- `PYTHON_DB_PORT` - PostgreSQL port
- `PYTHON_DB_NAME` - PostgreSQL database name
- `INVEST_TOKEN` - Tinkoff Invest API token (for local testing)
- `TINKOFF_API_ROOT_CERTS` - optional path to a PEM file with TLS root certificates for the Tinkoff gRPC channel only (needed on RU networks where Tinkoff serves NUC Minсifry-signed certificates; the bundle is trusted per-channel only, never install NUC roots into the OS keychain)

## Architecture

### Layer Structure

1. **gRPC Layer** (`app/grpcServices/`) - 5 service implementations exposing APIs
   - `UserGrpcService` - User registration, login, account management
   - `InvestGrpcService` - Trading instruments, market data, portfolio
   - `ModelGrpcService` - ML model management, training sessions
   - `BacktestGrpcService` - Backtest execution, grid search
   - `TradingDataGrpcService` - Candle data persistence

2. **Service Layer** (`app/services/`) - Business logic implementation
   - Uses domain models from `app/domain/models/`
   - Accesses data through repositories (`dataAccess/repositories/`)
   - Integrates with external APIs via clients

3. **Domain Layer** (`app/domain/`) - Business concepts
   - `models/` - Request/response models and domain entities
   - `exceptions/` - Custom business exceptions
   - `services/` - Service interfaces

4. **Data Access Layer** (`dataAccess/`)
   - `repositories/` - Database operations
   - `models/` - DAL entities mapped to database tables
   - `PgConnectionProvider` - PostgreSQL connection management using asyncpg

5. **Infrastructure** (`app/infrastructure/`)
   - `GrpcContextAccessor` - gRPC context access for extracting JWT claims
   - `JwtAuthorizationDecorator` - JWT validation decorator
   - Custom encoders for serialization

6. **Workers** (`app/workers/`) - Background processing
   - `ModelExecutionWorker` - Runs ML models periodically (60s interval)
   - `BacktestExecutionWorker` - Processes queued backtests (15s interval)
   - `GridSearchWorker` - Executes hyperparameter grid searches (15s interval)
   - `TrainingSessionWorker` - Manages model training (60s interval, max 3 simultaneous)

7. **External Clients** (`externalClients/TInvestApi/`)
   - Interfaces to Tinkoff Invest API (MarketData, Instruments, Operations, User)
   - Proto definitions in `proto/` directory

8. **ML Module** (`ml/`)
   - LSTM model training and execution
   - Trading simulation and backtesting
   - Data augmentation and normalization

### Dependency Injection

The application uses `dependency-injector` for DI. The container is configured in `app/server.py` with providers for:
- Database repositories
- External API clients
- Domain services
- gRPC services
- Background workers

### gRPC Services

All gRPC services are defined in `app/proto/*.proto` files:
- `user.proto` - User and account management
- `invest.proto` - Trading operations
- `model.proto` - ML model operations
- `backtest.proto` - Backtesting
- `trading_data.proto` - Market data

Server reflection is enabled for easier debugging with tools like grpcurl.
## Git commits

- Commit messages: short, 1-2 sentences, in the existing `[TAG]: description` style.
- Do NOT add `Co-Authored-By` trailers.
