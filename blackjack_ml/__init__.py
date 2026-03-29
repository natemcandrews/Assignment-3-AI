"""
Blackjack Strategy Bot - Supervised Machine Learning

A neural network-based Blackjack strategy bot that learns optimal play decisions
from mathematically proven basic strategy tables.

Modules:
    - game: Blackjack game engine and card handling
    - strategy: Basic strategy implementation
    - data: Data storage and dataset generation
    - model: Neural network model for strategy prediction
    - simulation: Monte Carlo simulation for evaluation
    - analysis: Analysis and visualization tools
"""

from .game import (
    Action, GameResult, GameState, RoundResult, SessionStats,
    BlackjackEngine, Card, Deck, Hand
)
from .strategy import BasicStrategy, create_basic_strategy_function
from .data import DataStorage, BlackjackDatasetGenerator
from .model import BlackjackStrategyNet, BlackjackStrategyModel
from .simulation import MonteCarloSimulator, SimulationConfig, SimulationResult
from .analysis import BlackjackAnalyzer

__version__ = '1.0.0'

__all__ = [
    # Game
    'Action',
    'GameResult',
    'GameState',
    'RoundResult',
    'SessionStats',
    'BlackjackEngine',
    'Card',
    'Deck',
    'Hand',
    # Strategy
    'BasicStrategy',
    'create_basic_strategy_function',
    # Data
    'DataStorage',
    'BlackjackDatasetGenerator',
    # Model
    'BlackjackStrategyNet',
    'BlackjackStrategyModel',
    # Simulation
    'MonteCarloSimulator',
    'SimulationConfig',
    'SimulationResult',
    # Analysis
    'BlackjackAnalyzer'
]