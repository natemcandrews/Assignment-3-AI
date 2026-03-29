# Blackjack Strategy Bot

A neural network-based Blackjack strategy bot that learns optimal play decisions from mathematically proven basic strategy tables.

## Project Overview

This project implements a supervised machine learning approach to learning Blackjack strategy. Unlike reinforcement learning, the model learns from a labeled dataset of optimal decisions derived from established basic strategy tables.

## Features

- **Game Engine**: Complete Blackjack game simulation with configurable rules
- **Basic Strategy**: Mathematically optimal strategy implementation
- **Neural Network**: Feedforward network with configurable architecture
- **Monte Carlo Simulation**: Statistical evaluation of strategies
- **Data Storage**: Persistent storage for initial states, simulation results, and model checkpoints
- **Analysis Tools**: Visualization and statistical analysis

## Project Structure

```
blackjack_ml/
├── __init__.py           # Package initialization
├── config.py             # Configuration dataclasses
├── main.py               # CLI entry point
├── game/
│   ├── __init__.py
│   ├── cards.py            # Card and Deck classes
│   └── engine.py            # Blackjack game engine
├── strategy/
│   ├── __init__.py
│   └── basic_strategy.py   # Basic strategy implementation
├── data/
│   ├── __init__.py
│   ├── storage.py           # Data storage utilities
│   └── dataset.py           # Dataset generation
├── model/
│   ├── __init__.py
│   └── network.py           # Neural network model
├── simulation/
│   ├── __init__.py
│   └── monte_carlo.py       # Monte Carlo simulation
├── analysis/
│   ├── __init__.py
│   └── visualizer.py         # Analysis and visualization
└── data/                   # Data storage directory (created at runtime)
    ├── initial_states/     # Basic strategy states
    ├── simulation_results/ # Simulation results
    ├── model_checkpoints/  # Saved models
    └── analysis/            # Analysis outputs
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python -m blackjack_ml.main train --samples 10000 --epochs 100
```

### Running Simulation

```bash
# Using basic strategy
python -m blackjack_ml.main simulate --num-hands 100000

# Using trained model
python -m blackjack_ml.main simulate --num-hands 100000 --model-path data/model.pt
```

### Analyzing Results

```bash
python -m blackjack_ml.main analyze
```

### Generating Training Data

```bash
python -m blackjack_ml.main generate --samples 50000
```

## Data Storage

The application stores data in the `data/` directory:

- **Initial States**: CSV/JSON/Parquet files with basic strategy states
- **Simulation Results**: JSON summaries and Parquet round data
- **Model Checkpoints**: Pickle files with model state and metrics
- **Analysis Results**: JSON files with analysis data

## Configuration

Key parameters can be configured via command-line arguments or by modifying `config.py`:

- Training: samples, epochs, batch_size, hidden_sizes, learning_rate
- Simulation: num_hands, sessions, bet, num_decks, rules
- Storage: data_dir, output_dir

## Analysis Features

The analyzer generates:
- Outcome distribution charts
- Action distribution charts
- ROI comparison charts
- Cumulative gain charts
- Detailed analysis reports

## Model Architecture

Default architecture: 3 hidden layers (128, 64, 32 neurons)

Input features:
- Player total (normalized)
- Dealer upcard (normalized)
- Is soft hand
- Is pair
- Pair value

Output: 4 classes (Hit, Stand, Double, Split)

## Theoretical Background

Basic strategy provides approximately 340 unique game states. The theoretical house edge with perfect basic strategy is approximately 0.5%.

The model is trained to replicate these optimal decisions and evaluated on its ability to generalize to similar game states.