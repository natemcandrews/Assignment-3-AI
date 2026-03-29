"""
Monte Carlo simulation for Blackjack strategy evaluation.
"""
import time
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm

from ..game import BlackjackEngine, Action, GameResult
from ..strategy import create_basic_strategy_function
from ..data.storage import rounds_to_dataframe


@dataclass
class SimulationConfig:
    """Configuration for Monte Carlo simulation."""
    num_hands: int = 10000
    num_sessions: int = 1
    bet: float = 1.0
    num_decks: int = 6
    blackjack_pays: float = 1.5
    dealer_hits_soft_17: bool = False
    seed: Optional[int] = None
    
    def to_dict(self) -> Dict:
        return {
            'num_hands': self.num_hands,
            'num_sessions': self.num_sessions,
            'bet': self.bet,
            'num_decks': self.num_decks,
            'blackjack_pays': self.blackjack_pays,
            'dealer_hits_soft_17': self.dealer_hits_soft_17,
            'seed': self.seed
        }


@dataclass
class SimulationResult:
    """Results from a Monte Carlo simulation."""
    config: SimulationConfig
    total_hands: int = 0
    wins: int = 0
    losses: int = 0
    pushes: int = 0
    blackjacks: int = 0
    busts: int = 0
    total_bet: float = 0.0
    total_payout: float = 0.0
    action_counts: Dict[str, int] = field(default_factory=dict)
    rounds_data: Optional[np.ndarray] = None
    session_stats: List[Dict] = field(default_factory=list)
    execution_time: float = 0.0
    
    @property
    def win_rate(self) -> float:
        if self.total_hands == 0:
            return 0.0
        return self.wins / self.total_hands
    
    @property
    def loss_rate(self) -> float:
        if self.total_hands == 0:
            return 0.0
        return self.losses / self.total_hands
    
    @property
    def push_rate(self) -> float:
        if self.total_hands == 0:
            return 0.0
        return self.pushes / self.total_hands
    
    @property
    def net_gain(self) -> float:
        return self.total_payout - self.total_bet
    
    @property
    def roi(self) -> float:
        if self.total_bet == 0:
            return 0.0
        return (self.net_gain / self.total_bet) * 100
    
    @property
    def avg_bet(self) -> float:
        if self.total_hands == 0:
            return 0.0
        return self.total_bet / self.total_hands
    
    @property
    def hands_per_second(self) -> float:
        if self.execution_time == 0:
            return 0.0
        return self.total_hands / self.execution_time
    
    def to_dict(self) -> Dict:
        return {
            'config': self.config.to_dict(),
            'total_hands': self.total_hands,
            'wins': self.wins,
            'losses': self.losses,
            'pushes': self.pushes,
            'blackjacks': self.blackjacks,
            'busts': self.busts,
            'total_bet': self.total_bet,
            'total_payout': self.total_payout,
            'net_gain': self.net_gain,
            'win_rate': self.win_rate,
            'loss_rate': self.loss_rate,
            'push_rate': self.push_rate,
            'roi': self.roi,
            'avg_bet': self.avg_bet,
            'action_counts': self.action_counts,
            'execution_time': self.execution_time,
            'hands_per_second': self.hands_per_second
        }


class MonteCarloSimulator:
    """
    Monte Carlo simulator for Blackjack strategies.
    Runs many hands to evaluate strategy performance.
    """
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        """
        Initialize the simulator.
        
        Args:
            config: Simulation configuration
        """
        self.config = config or SimulationConfig()
    
    def run_session(
        self,
        strategy: Optional[Callable] = None,
        record_rounds: bool = False,
        progress_bar: bool = False
    ) -> Tuple[Dict, List]:
        """
        Run a single simulation session.
        
        Args:
            strategy: Strategy function, or None for basic strategy
            record_rounds: Whether to record individual rounds
            progress_bar: Whether to show progress bar
            
        Returns:
            Tuple of (session_stats, rounds_list)
        """
        if strategy is None:
            strategy = create_basic_strategy_function()
        
        engine = BlackjackEngine(
            num_decks=self.config.num_decks,
            blackjack_pays=self.config.blackjack_pays,
            dealer_hits_soft_17=self.config.dealer_hits_soft_17
        )
        
        if progress_bar:
            iterator = tqdm(range(self.config.num_hands), desc="Simulating")
        else:
            iterator = range(self.config.num_hands)
        
        rounds = []
        stats = {
            'hands_played': 0,
            'wins': 0,
            'losses': 0,
            'pushes': 0,
            'blackjacks': 0,
            'busts': 0,
            'total_bet': 0.0,
            'total_payout': 0.0,
            'action_counts': {}
        }
        
        for _ in iterator:
            result = engine.play_round(self.config.bet, strategy)
            
            stats['hands_played'] += 1
            stats['total_bet'] += result.bet
            stats['total_payout'] += result.payout
            
            if result.result == GameResult.WIN:
                stats['wins'] += 1
            elif result.result == GameResult.LOSS:
                stats['losses'] += 1
            elif result.result == GameResult.PUSH:
                stats['pushes'] += 1
            elif result.result == GameResult.BLACKJACK:
                stats['blackjacks'] += 1
                stats['wins'] += 1
            elif result.result == GameResult.BUST:
                stats['busts'] += 1
                stats['losses'] += 1
            
            for action in result.actions_taken:
                stats['action_counts'][action.value] = \
                    stats['action_counts'].get(action.value, 0) + 1
            
            if record_rounds:
                rounds.append(result)
        
        return stats, rounds
    
    def run(
        self,
        strategy: Optional[Callable] = None,
        record_rounds: bool = False,
        progress_bar: bool = True
    ) -> SimulationResult:
        """
        Run the full Monte Carlo simulation.
        
        Args:
            strategy: Strategy function to evaluate
            record_rounds: Whether to record all rounds
            progress_bar: Whether to show progress bar
            
        Returns:
            SimulationResult with all statistics
        """
        start_time = time.time()
        
        result = SimulationResult(config=self.config)
        
        # Set random seed if provided
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
        
        for session_idx in range(self.config.num_sessions):
            if progress_bar and self.config.num_sessions > 1:
                print(f"Session {session_idx + 1}/{self.config.num_sessions}")
            
            session_stats, session_rounds = self.run_session(
                strategy=strategy,
                record_rounds=record_rounds,
                progress_bar=progress_bar and self.config.num_sessions == 1
            )
            
            # Aggregate stats
            result.total_hands += session_stats['hands_played']
            result.wins += session_stats['wins']
            result.losses += session_stats['losses']
            result.pushes += session_stats['pushes']
            result.blackjacks += session_stats['blackjacks']
            result.busts += session_stats['busts']
            result.total_bet += session_stats['total_bet']
            result.total_payout += session_stats['total_payout']
            
            for action, count in session_stats['action_counts'].items():
                result.action_counts[action] = result.action_counts.get(action, 0) + count
            
            result.session_stats.append(session_stats)
            
            if record_rounds:
                # Convert rounds to DataFrame format
                if result.rounds_data is None:
                    result.rounds_data = rounds_to_dataframe(session_rounds)
                else:
                    import pandas as pd
                    new_data = rounds_to_dataframe(session_rounds)
                    result.rounds_data = pd.concat([result.rounds_data, new_data], ignore_index=True)
        
        result.execution_time = time.time() - start_time
        
        return result
    
    def compare_strategies(
        self,
        strategies: Dict[str, Callable],
        record_rounds: bool = False,
        progress_bar: bool = True
    ) -> Dict[str, SimulationResult]:
        """
        Compare multiple strategies.
        
        Args:
            strategies: Dictionary of strategy name -> function
            record_rounds: Whether to record rounds
            progress_bar: Whether to show progress bar
            
        Returns:
            Dictionary of strategy name -> SimulationResult
        """
        results = {}
        
        for name, strategy in strategies.items():
            if progress_bar:
                print(f"\n=== Simulating: {name} ===")
            
            result = self.run(
                strategy=strategy,
                record_rounds=record_rounds,
                progress_bar=progress_bar
            )
            results[name] = result
        
        return results


def run_single_session(args: Tuple) -> Dict:
    """
    Worker function for parallel simulation.
    
    Args:
        args: Tuple of (config_dict, strategy_func, record_rounds)
        
    Returns:
        Session statistics dictionary
    """
    config_dict, strategy_func, record_rounds = args
    
    config = SimulationConfig(**config_dict)
    simulator = MonteCarloSimulator(config)
    
    stats, rounds = simulator.run_session(
        strategy=strategy_func,
        record_rounds=record_rounds
    )
    
    return stats


class ParallelSimulator(MonteCarloSimulator):
    """
    Parallel Monte Carlo simulator using multiprocessing.
    """
    
    def __init__(
        self, 
        config: Optional[SimulationConfig] = None,
        num_workers: Optional[int] = None
    ):
        """
        Initialize parallel simulator.
        
        Args:
            config: Simulation configuration
            num_workers: Number of parallel workers (default: CPU count)
        """
        super().__init__(config)
        self.num_workers = num_workers or os.cpu_count() or 4
    
    def run(
        self,
        strategy: Optional[Callable] = None,
        record_rounds: bool = False,
        progress_bar: bool = True
    ) -> SimulationResult:
        """
        Run parallel Monte Carlo simulation.
        
        Args:
            strategy: Strategy function to evaluate
            record_rounds: Whether to record rounds
            progress_bar: Whether to show progress
            
        Returns:
            SimulationResult with aggregated statistics
        """
        import os
        
        if strategy is None:
            strategy = create_basic_strategy_function()
        
        start_time = time.time()
        result = SimulationResult(config=self.config)
        
        # Distribute hands across workers
        hands_per_worker = self.config.num_hands // self.num_workers
        
        # Create worker configs
        worker_configs = []
        for i in range(self.num_workers):
            worker_config = SimulationConfig(
                num_hands=hands_per_worker,
                num_sessions=1,
                bet=self.config.bet,
                num_decks=self.config.num_decks,
                blackjack_pays=self.config.blackjack_pays,
                dealer_hits_soft_17=self.config.dealer_hits_soft_17,
                seed=self.config.seed + i if self.config.seed else None
            )
            worker_configs.append((worker_config.to_dict(), strategy, record_rounds))
        
        # Run workers
        if progress_bar:
            print(f"Running {self.num_workers} parallel workers...")
        
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(run_single_session, args) for args in worker_configs]
            
            for future in as_completed(futures):
                session_stats = future.result()
                
                # Aggregate
                result.total_hands += session_stats['hands_played']
                result.wins += session_stats['wins']
                result.losses += session_stats['losses']
                result.pushes += session_stats['pushes']
                result.blackjacks += session_stats['blackjacks']
                result.busts += session_stats['busts']
                result.total_bet += session_stats['total_bet']
                result.total_payout += session_stats['total_payout']
                
                for action, count in session_stats['action_counts'].items():
                    result.action_counts[action] = result.action_counts.get(action, 0) + count
                
                result.session_stats.append(session_stats)
        
        result.execution_time = time.time() - start_time
        
        return result


def calculate_theoretical_edge() -> Dict[str, float]:
    """
    Calculate theoretical house edge with basic strategy.
    
    Returns:
        Dictionary with theoretical statistics
    """
    # These are well-known values for basic strategy
    return {
        'house_edge': 0.005,  # ~0.5% house edge with perfect basic strategy
        'expected_win_rate': 0.432,  # ~43.2% win rate
        'expected_push_rate': 0.085,  # ~8.5% push rate
        'expected_loss_rate': 0.483,  # ~48.3% loss rate
        'blackjack_rate': 0.048,  # ~4.8% blackjack rate
    }