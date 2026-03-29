"""
Data storage module for Blackjack ML project.
Handles storing and retrieving game states, simulation results, and model data.
"""
import os
import json
import pickle
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path

import pandas as pd
import numpy as np

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False


class DataStorage:
    """
    Handles persistent storage of Blackjack data.
    Supports multiple storage backends: JSON, CSV, HDF5, Parquet.
    """
    
    def __init__(self, base_dir: str = "data"):
        """
        Initialize data storage.
        
        Args:
            base_dir: Base directory for storing data files
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.base_dir / "initial_states").mkdir(exist_ok=True)
        (self.base_dir / "simulation_results").mkdir(exist_ok=True)
        (self.base_dir / "model_checkpoints").mkdir(exist_ok=True)
        (self.base_dir / "analysis").mkdir(exist_ok=True)
    
    def save_initial_states(self, states: List[Dict], format: str = "csv") -> str:
        """
        Save initial game states (basic strategy table).
        
        Args:
            states: List of state dictionaries
            format: Storage format ('csv', 'json', 'parquet')
            
        Returns:
            Path to saved file
        """
        df = pd.DataFrame(states)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == "csv":
            filepath = self.base_dir / "initial_states" / f"basic_strategy_{timestamp}.csv"
            df.to_csv(filepath, index=False)
        elif format == "json":
            filepath = self.base_dir / "initial_states" / f"basic_strategy_{timestamp}.json"
            df.to_json(filepath, orient="records", indent=2)
        elif format == "parquet":
            filepath = self.base_dir / "initial_states" / f"basic_strategy_{timestamp}.parquet"
            df.to_parquet(filepath, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        # Also save a "latest" version
        latest_path = self.base_dir / "initial_states" / f"basic_strategy_latest.{format}"
        if format == "csv":
            df.to_csv(latest_path, index=False)
        elif format == "json":
            df.to_json(latest_path, orient="records", indent=2)
        elif format == "parquet":
            df.to_parquet(latest_path, index=False)
        
        return str(filepath)
    
    def load_initial_states(self, filename: Optional[str] = None) -> pd.DataFrame:
        """
        Load initial game states.
        
        Args:
            filename: Specific file to load, or None for latest
            
        Returns:
            DataFrame with initial states
        """
        if filename:
            filepath = self.base_dir / "initial_states" / filename
        else:
            # Try to find the latest file
            for fmt in ["csv", "parquet", "json"]:
                latest = self.base_dir / "initial_states" / f"basic_strategy_latest.{fmt}"
                if latest.exists():
                    filepath = latest
                    break
            else:
                raise FileNotFoundError("No initial states file found")
        
        if filepath.suffix == ".csv":
            return pd.read_csv(filepath)
        elif filepath.suffix == ".parquet":
            return pd.read_parquet(filepath)
        elif filepath.suffix == ".json":
            return pd.read_json(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    def save_simulation_results(
        self, 
        results: Dict[str, Any],
        rounds_data: Optional[pd.DataFrame] = None,
        session_id: Optional[str] = None
    ) -> str:
        """
        Save simulation results.
        
        Args:
            results: Dictionary with session statistics
            rounds_data: Optional DataFrame with individual round data
            session_id: Optional session identifier
            
        Returns:
            Path to saved file
        """
        if session_id is None:
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save summary
        summary_path = self.base_dir / "simulation_results" / f"session_{session_id}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save rounds data if provided
        if rounds_data is not None:
            rounds_path = self.base_dir / "simulation_results" / f"session_{session_id}_rounds.parquet"
            rounds_data.to_parquet(rounds_path, index=False)
        
        return str(summary_path)
    
    def load_simulation_results(self, session_id: str) -> tuple:
        """
        Load simulation results for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Tuple of (summary dict, rounds DataFrame or None)
        """
        summary_path = self.base_dir / "simulation_results" / f"session_{session_id}_summary.json"
        rounds_path = self.base_dir / "simulation_results" / f"session_{session_id}_rounds.parquet"
        
        with open(summary_path, 'r') as f:
            summary = json.load(f)
        
        rounds = None
        if rounds_path.exists():
            rounds = pd.read_parquet(rounds_path)
        
        return summary, rounds
    
    def list_simulation_sessions(self) -> List[str]:
        """
        List all available simulation sessions.
        
        Returns:
            List of session IDs
        """
        sessions = set()
        results_dir = self.base_dir / "simulation_results"
        
        for f in results_dir.glob("session_*_summary.json"):
            # Extract session ID from filename
            parts = f.stem.split('_')
            if len(parts) >= 3:
                session_id = '_'.join(parts[1:-1])
                sessions.add(session_id)
        
        return sorted(list(sessions))
    
    def save_model_checkpoint(
        self,
        model_state: Dict,
        hyperparameters: Dict,
        metrics: Dict,
        checkpoint_id: Optional[str] = None
    ) -> str:
        """
        Save model checkpoint.
        
        Args:
            model_state: Model state dictionary
            hyperparameters: Training hyperparameters
            metrics: Evaluation metrics
            checkpoint_id: Optional checkpoint identifier
            
        Returns:
            Path to saved checkpoint
        """
        if checkpoint_id is None:
            checkpoint_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        checkpoint = {
            'model_state': model_state,
            'hyperparameters': hyperparameters,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        filepath = self.base_dir / "model_checkpoints" / f"checkpoint_{checkpoint_id}.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(checkpoint, f)
        
        return str(filepath)
    
    def load_model_checkpoint(self, checkpoint_id: str) -> Dict:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_id: Checkpoint identifier
            
        Returns:
            Checkpoint dictionary
        """
        filepath = self.base_dir / "model_checkpoints" / f"checkpoint_{checkpoint_id}.pkl"
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    def list_model_checkpoints(self) -> List[str]:
        """
        List all available model checkpoints.
        
        Returns:
            List of checkpoint IDs
        """
        checkpoints = []
        checkpoint_dir = self.base_dir / "model_checkpoints"
        
        for f in checkpoint_dir.glob("checkpoint_*.pkl"):
            parts = f.stem.split('_', 1)
            if len(parts) == 2:
                checkpoints.append(parts[1])
        
        return sorted(checkpoints)
    
    def save_analysis_results(
        self,
        analysis_data: Dict[str, Any],
        analysis_name: str
    ) -> str:
        """
        Save analysis results.
        
        Args:
            analysis_data: Dictionary with analysis results
            analysis_name: Name for the analysis
            
        Returns:
            Path to saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.base_dir / "analysis" / f"{analysis_name}_{timestamp}.json"
        
        with open(filepath, 'w') as f:
            json.dump(analysis_data, f, indent=2, default=str)
        
        return str(filepath)


class HDF5Storage:
    """
    HDF5-based storage for large-scale simulation data.
    More efficient for storing millions of game records.
    """
    
    def __init__(self, filepath: str = "data/blackjack_data.h5"):
        """
        Initialize HDF5 storage.
        
        Args:
            filepath: Path to HDF5 file
        """
        if not HAS_HDF5:
            raise ImportError("h5py is required for HDF5 storage")
        
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
    
    def append_simulation_data(
        self,
        data: pd.DataFrame,
        dataset: str = "simulations"
    ) -> None:
        """
        Append simulation data to HDF5 file.
        
        Args:
            data: DataFrame with simulation data
            dataset: Dataset name within the file
        """
        with h5py.File(self.filepath, 'a') as f:
            if dataset in f:
                # Append to existing dataset
                existing = pd.read_hdf(self.filepath, key=dataset)
                data = pd.concat([existing, data], ignore_index=True)
            
            # Use pandas to_hdf for convenience
            data.to_hdf(self.filepath, key=dataset, mode='a', append=False)
    
    def read_simulation_data(
        self,
        dataset: str = "simulations",
        where: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Read simulation data from HDF5 file.
        
        Args:
            dataset: Dataset name
            where: Optional query string
            
        Returns:
            DataFrame with simulation data
        """
        return pd.read_hdf(self.filepath, key=dataset, where=where)
    
    def store_initial_odds(self, odds_data: Dict) -> None:
        """
        Store initial odds/probabilities.
        
        Args:
            odds_data: Dictionary with odds data
        """
        with h5py.File(self.filepath, 'a') as f:
            if 'odds' not in f:
                f.create_group('odds')
            
            for key, value in odds_data.items():
                if isinstance(value, (list, np.ndarray)):
                    f['odds'].create_dataset(key, data=np.array(value))
                else:
                    f['odds'].attrs[key] = value
    
    def read_initial_odds(self) -> Dict:
        """
        Read initial odds/probabilities.
        
        Returns:
            Dictionary with odds data
        """
        odds_data = {}
        
        with h5py.File(self.filepath, 'r') as f:
            if 'odds' not in f:
                return odds_data
            
            odds_group = f['odds']
            for key in odds_group.keys():
                odds_data[key] = odds_group[key][:]
            
            for key in odds_group.attrs:
                odds_data[key] = odds_group.attrs[key]
        
        return odds_data


def rounds_to_dataframe(rounds: List) -> pd.DataFrame:
    """
    Convert round results to DataFrame for analysis.
    
    Args:
        rounds: List of RoundResult objects
        
    Returns:
        DataFrame with round data
    """
    records = []
    
    for r in rounds:
        record = {
            'player_total': r.initial_state.player_total,
            'dealer_upcard': r.initial_state.dealer_upcard_value,
            'is_soft': r.initial_state.is_soft,
            'is_pair': r.initial_state.is_pair,
            'pair_value': r.initial_state.pair_value or 0,
            'actions': [a.value for a in r.actions_taken],
            'final_player_value': r.final_player_value,
            'dealer_value': r.dealer_value,
            'result': r.result.value,
            'bet': r.bet,
            'payout': r.payout,
            'net_gain': r.net_gain,
            'player_blackjack': r.player_blackjack,
            'dealer_blackjack': r.dealer_blackjack
        }
        records.append(record)
    
    return pd.DataFrame(records)