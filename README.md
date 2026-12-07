---
title: Stock Trading RL Environment
emoji: 📈
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
tags:
  - openenv
  - reinforcement-learning
  - finance
  - trading
---

# Stock Trading RL Environment

A real-world OpenEnv environment that simulates daily stock trading on Indian equity markets (NIFTY stocks). Features a **neural world model** (1.22M param causal transformer) that generates novel market scenarios, forcing LLM agents to learn genuine trading intuition instead of memorizing historical data.

**Result: Base model 0.300 -> SFT 0.417 -> GRPO 0.537 (79% improvement)**

## Hackathon Submission

| Resource | Link |
|----------|------|
| Live Environment | [HF Space](https://huggingface.co/spaces/sarthakbiswas/stock-trader-env) |
| Training Notebook | [Colab](https://colab.research.google.com/drive/1CvzjO5F53T3Hx0zCXEQrgVCFe5uWpc4Z?usp=sharing) |
| Blog Post | [BLOG.md](https://huggingface.co/spaces/sarthakbiswas/stock-trader-env/blob/main/BLOG.md) |
| Best Model (GRPO, 0.537) | [HF Hub](https://huggingface.co/sarthakbiswas/stock-trader-grpo-neural-model) |
| Market Data (264K rows) | [HF Dataset](https://huggingface.co/datasets/sarthakbiswas/stock-trader-market-data) |
| Training Data (~11K distilled) | [HF Dataset](https://huggingface.co/datasets/sarthakbiswas/stock-trader-sft-v3) |
| GitHub | [Repository](https://github.com/sarthakbiswas97/stock-trader-env) |

Built for the [Meta PyTorch OpenEnv Hackathon](https://pytorch.org/blog/openenv/) (Theme 3: World Modeling + Theme 4: Self-Improvement).

## Why This Environment?

Stock trading is one of the most genuine real-world decision-making tasks — it requires reading market signals, managing risk, sizing positions, and knowing when NOT to act. This environment captures that complexity across 3 difficulty levels, using real price data from 109 NIFTY stocks spanning 2015-2026 (~264,000 rows of market history).

Unlike toy environments, agents must deal with:
- **Transaction costs and slippage** that eat into returns
- **Position limits** that force diversification
- **Regime gates** that penalize trading during market-wide downturns
- **Meaningful reward shaping** — not just end-of-episode binary scores

Fully compliant with the [OpenEnv](https://github.com/meta-pytorch/OpenEnv) specification — typed Pydantic models, `step()`/`reset()`/`state()` interface, `openenv.yaml` metadata, and validated via `openenv validate`. All episodes are **seed-reproducible** for deterministic evaluation.

## Action Space

Actions are plain text strings that any LLM can produce:

| Action | Example | Description |
|--------|---------|-------------|
| `HOLD` | `HOLD` | Do nothing this day |
| `BUY` | `BUY` | Buy the stock (single-stock task only) |
| `SELL` | `SELL` | Sell entire position (single-stock task only) |
| `BUY <SYMBOL>` | `BUY RELIANCE` | Buy a specific stock (multi-stock tasks) |
| `SELL <SYMBOL>` | `SELL INFY` | Sell entire position in a stock |
| `BUY <SYMBOL> <FRACTION>` | `BUY TCS 0.3` | Buy using 30% of available cash |
| `SELL <SYMBOL> <FRACTION>` | `SELL TCS 0.3` | Sell 30% of position in a stock |

Invalid actions default to `HOLD` — the environment never crashes on bad input.

## Observation Space

Each step returns a `MarketObservation` (Pydantic model):

```python
class MarketObservation(BaseModel):
    done: bool                    # Whether the episode has ended
    reward: float                 # Reward for the last action
    day: int                      # Current trading day (1-indexed)
    total_days: int               # Total days in this episode
    portfolio_value: float        # Total value (cash + positions)
    cash: float                   # Available cash
    positions: list[PositionInfo] # Open positions with P&L
    market_summary: str           # Human-readable market state for LLM
    available_actions: list[str]  # Valid actions the agent can take
    task_id: str                  # Current task identifier
    score: float                  # Current grader score (0.0-1.0)
```

The `market_summary` field provides a rich text description including:
- Current prices and daily changes for each stock
- Technical indicators: RSI, MACD, Bollinger Band position, trend, momentum, volatility
- Volume analysis (spike detection relative to 20-day average)
- Position summary with P&L percentages
- Constraint reminders (costs, limits, trades remaining)
- Regime gate warnings when market breadth is weak

## Tasks

### Task 1: `single_stock` (Easy)

Trade a single stock (RELIANCE) over 20 days with no constraints.

| Parameter | Value |
|-----------|-------|
| Stocks | RELIANCE |
| Episode length | 20 days |
| Initial capital | Rs 100,000 |
| Transaction cost | 0% |
| Slippage | 0% |
| Position limit | 100% (can go all-in) |
| Max trades/day | Unlimited |

**Grader:** Compares agent return against buy-and-hold benchmark. Score 0.5+ means matching the market; 0.8+ means significantly beating it.

### Task 2: `portfolio` (Medium)

Manage a 10-stock portfolio over 30 days with realistic trading costs and position limits.

| Parameter | Value |
|-----------|-------|
| Stocks | RELIANCE, INFY, TCS, HDFCBANK, SBIN, ICICIBANK, BHARTIARTL, ITC, KOTAKBANK, LT |
| Episode length | 30 days |
| Initial capital | Rs 200,000 |
| Transaction cost | 0.1% per trade |
| Slippage | 0.1% |
| Position limit | Max 30% in any single stock |
| Max trades/day | 10 |

**Grader:** Weighted composite — 60% risk-adjusted return (Sharpe-like), 25% discipline (no violations), 15% activity balance (not too passive, not overtrading).

### Task 3: `full_autonomous` (Hard)

Trade 25 stocks over 40 days with regime gate, tight position limits, and realistic costs. The agent must learn WHEN NOT to trade.

| Parameter | Value |
|-----------|-------|
| Stocks | 25 NIFTY stocks (RELIANCE, INFY, TCS, HDFCBANK, SBIN, ICICIBANK, BHARTIARTL, ITC, KOTAKBANK, LT, AXISBANK, BAJFINANCE, SUNPHARMA, TITAN, HINDUNILVR, HCLTECH, WIPRO, NTPC, POWERGRID, ADANIENT, TATASTEEL, JSWSTEEL, COALINDIA, ONGC, MARUTI) |
| Episode length | 40 days |
| Initial capital | Rs 500,000 |
| Transaction cost | 0.1% per trade |
| Slippage | 0.2% |
| Position limit | Max 15% in any single stock |
| Max trades/day | 5 |
| Regime gate | Active — blocks trading when >70% stocks declining or avg change < -0.5% |

**Grader:** Weighted composite — 35% absolute return, 25% risk-adjusted return, 25% regime discipline (respected gate when active), 15% risk management (violations + max drawdown).

## Setup

### Prerequisites

- Python 3.10+
- Docker (for containerized deployment)

### Install

```bash
pip install -r requirements.txt
```

### Run locally

```bash
# 1. Build the Docker image
docker build -t stock-trader-env .

# 2. Run the baseline agent (launches the Docker container automatically)
IMAGE_NAME=stock-trader-env HF_TOKEN=your-key-here python inference.py
```

Or without Docker (for development):

```bash
# Start the environment server directly
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_TOKEN` / `API_KEY` | API key for the LLM endpoint | (required) |
| `API_BASE_URL` | LLM API endpoint | `https://router.huggingface.co/v1` |
| `MODEL_NAME` | Model identifier (baseline tested with `gpt-4o-mini`) | `Qwen/Qwen2.5-72B-Instruct` |
| `IMAGE_NAME` | Docker image name for the environment (built locally or pulled from HF) | `stock-trader-env` |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/reset` | Start new episode (JSON body: `{"task_id": "single_stock", "seed": 42}`) |
| `POST` | `/step` | Take an action (JSON body: `{"action": {"action": "BUY RELIANCE"}}`) |
| `GET` | `/state` | Get episode metadata |
| `GET` | `/schema` | Action/observation JSON schemas |
| `WebSocket` | `/ws` | Persistent session (recommended for agents) |

## Architecture

```
Agent connects via WebSocket (/ws)
        │
        ▼
┌─ Environment (server/environment.py) ─────────────────────┐
│                                                            │
│   reset(task_id, seed)                                     │
│     └─ MarketSimulator picks random window in 5yr history  │
│     └─ Portfolio initialized with task capital              │
│     └─ FeatureEngine computes indicators from 50-day       │
│        lookback (RSI, MACD, Bollinger, trend, momentum,    │
│        volume, volatility)                                 │
│     └─ Returns MarketObservation with human-readable text  │
│                                                            │
│   step(action)                                             │
│     └─ Parse action (BUY/SELL/HOLD + symbol + fraction)    │
│     └─ Check constraints (trade limits, position limits)   │
│     └─ Check regime gate (hard task: market breadth)       │
│     └─ Execute trade with slippage + transaction costs     │
│     └─ Advance one day in historical data                  │
│     └─ Compute reward (PnL + discipline - penalties)       │
│     └─ Grader scores performance (0.0–1.0)                 │
│     └─ Returns new MarketObservation                       │
│                                                            │
│   state() → episode metadata                               │
│                                                            │
└────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ Grader (server/tasks.py) ────────────────────────────────┐
│  single_stock: agent return vs buy-and-hold benchmark      │
│  portfolio:    60% Sharpe + 25% discipline + 15% activity  │
│  full_auto:    35% return + 25% risk-adj + 25% regime      │
│                + 15% risk management                       │
│  All graders are deterministic with same seed              │
└────────────────────────────────────────────────────────────┘
```

The **MarketSimulator** replays real historical prices — each seed selects a different window in 5 years of data, so the agent encounters bull markets, bear markets, high volatility, and sideways conditions across episodes. The **FeatureEngine** converts raw OHLCV data into human-readable technical analysis text that any LLM can reason about without needing numeric arrays.

## Reward Design

Rewards provide signal at every step, not just end-of-episode:

- **PnL reward** — Scaled daily portfolio return (primary signal)
- **Risk discipline bonus** — Small positive reward for staying within position limits (only when agent has active positions — no free reward for holding empty)
- **Regime gate penalty** — Negative reward (-0.3) for trading during market-wide downturns (hard task only)
- **Trade limit violation** — Penalty (-0.1) for exceeding daily trade limits
- **Invalid sell penalty** — Penalty (-0.05) for attempting to sell a stock not held

Reward values range from approximately -0.30 to +0.20 per step, providing rich gradient signal for RL training. The reward is **never sparse** — even HOLD actions receive PnL-based feedback when the agent has positions.

## Market Data

Real historical daily OHLCV data for [109 NIFTY stocks](https://huggingface.co/datasets/sarthakbiswas/stock-trader-market-data) (NIFTY 50 + select NIFTY 100) spanning 2015-2026 (~264,000 rows). Each episode picks a random start window (with 50-day lookback buffer for indicator computation), ensuring diverse market conditions across runs.

## Neural World Model

A 1.22M parameter causal transformer trained on the market data generates synthetic but realistic OHLCV prices. Volatility calibration: 0.94x real markets. Every episode is stochastic, the agent cannot memorize its way to a high score. The world model is a drop-in replacement for static CSV replay.

## Training Results

15 model iterations across SFT, RAFT, and GRPO. Full details in [BLOG.md](BLOG.md).

| Model | Static Env | Neural Env | Method |
|-------|-----------|-----------|--------|
| [DeepSeek 7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) (base) | 0.300 | 0.298 | No training |
| [SFT v3](https://huggingface.co/sarthakbiswas/stock-trader-sft-v3-model) (distilled) | 0.399 | 0.417 | ~11K reverse-distilled examples |
| [GRPO v3.2](https://huggingface.co/sarthakbiswas/stock-trader-grpo-v3.2-model) ckpt-400 | - | 0.485 | RL against improved neural env |
| **[GRPO neural](https://huggingface.co/sarthakbiswas/stock-trader-grpo-neural-model)** | **0.470** | **0.537** | **RL against neural env (best)** |

Training used [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) + [Unsloth](https://github.com/unslothai/unsloth) with QLoRA on DeepSeek-R1-Distill-Qwen-7B.

### Training Curves (from real runs)

![Training curves: SFT loss, GRPO KL divergence, trading reward, and learning curve showing 0.300 to 0.537 improvement](https://raw.githubusercontent.com/sarthakbiswas97/stock-trader-env/v3/world-model/results/training_curves_final.png)

*Top-left: Learning curve across training stages. Top-right: SFT training loss (best checkpoint at step 200, not final step). Bottom-left: GRPO KL divergence stayed under 0.35 (previous run hit 4.2 and collapsed). Bottom-right: GRPO trading reward signal over 300 steps.*

### World Model: Neural vs Static Environment

![Causal transformer world model comparison: volatility ratio, MAE, direction accuracy, and sample price trajectories](https://raw.githubusercontent.com/sarthakbiswas97/stock-trader-env/v3/world-model/results/comparison_results.png)

*Causal transformer (1.22M params) achieves 0.94x real-market volatility with 3x lower prediction error than CNN+GRU baseline. Every episode generates unique price trajectories the agent has never seen.*

Training logs and eval results in [results/](https://github.com/sarthakbiswas97/stock-trader-env/tree/main/results)

## Baseline Scores

*Scores produced with seed=42 using gpt-4o-mini via the baseline inference script.*

| Task | Score | Steps | Agent Behavior |
|------|-------|-------|----------------|
| `single_stock` | 0.290 | 20 | One buy-sell cycle on RELIANCE, mostly held with no position |
| `portfolio` | 0.599 | 30 | Active trading across 8 of 10 stocks, good diversification |
| `full_autonomous` | 0.443 | 40 | Traded 12 of 25 stocks with fractional sizing, hit regime penalty on KOTAKBANK |

## Project Structure

```
stock-trader-env/
├── server/
│   ├── app.py                # OpenEnv server (via create_app)
│   ├── environment.py        # Core RL environment orchestrator
│   ├── portfolio.py          # Portfolio tracking, drawdown, risk
│   ├── action_parser.py      # Action string parsing
│   ├── execution.py          # Trade execution with capacity scaling
│   ├── reward.py             # HOLD evaluation, holding costs, streak penalties
│   ├── observation_builder.py # Text observation with risk summary
│   ├── market_simulator.py   # Historical data replay
│   ├── neural_simulator.py   # Neural world model (causal transformer)
│   ├── feature_engine.py     # Technical indicators to text
│   ├── mistake_tracker.py    # 7-type trading error detection
│   └── tasks.py              # Task configs + grading functions
├── scripts/
│   ├── train_grpo.py         # GRPO training (TRL + Unsloth)
│   ├── train_sft.py          # SFT training
│   ├── eval_sft.py           # Model evaluation
│   └── collect_model_episodes.py  # Episode collection for RAFT/GRPO
├── training/
│   ├── gym_wrapper.py        # Gymnasium wrapper
│   ├── evaluate.py           # Standardized eval harness
│   └── judge_prompt.py       # LLM-as-Judge rubric
├── results/                  # Training logs, eval JSONs, plots
├── notebooks/                # Training notebook
├── BLOG.md                   # Hackathon blog post
├── models.py                 # Pydantic data contracts
├── client.py                 # Typed OpenEnv client
├── inference.py              # Baseline LLM agent
├── openenv.yaml              # OpenEnv metadata
├── Dockerfile                # Container definition
└── requirements.txt          # Python dependencies
```

## License

MIT
