"""
Configuration for Blackjack ML application.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    samples: int = 10000
    epochs: int = 100
    batch_size: int = 64
    hidden_sizes: list = (128, 64, 32)
    dropout: float = 0.2
    learning_rate: float = 0.001
    noise: bool = False
    noise_ratio: float = 0.05
    seed: Optional[int] = 42


@dataclass
class SimulationConfig:
    """Configuration for Monte Carlo simulation."""
    num_hands: int = 10000
    sessions: int = 1
    bet: float = 1.0
    num_decks: int = 6
    blackjack_pays: str = "3:2"  # "3:2" or "6:5"
    dealer_hits_soft_17: bool = False
    seed: Optional[int] = 42


@dataclass
class AnalysisConfig:
    """Configuration for analysis output."""
    output_dir: str = "analysis_output"
    generate_report: bool = True
    generate_visualizations: bool = True