"""
Dataset generation for Blackjack ML model.
Creates training data from basic strategy and augmented samples.
"""
import random
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd

from ..game import Action, Hand, Card, Rank, Suit
from ..strategy import BasicStrategy


class BlackjackDatasetGenerator:
    """
    Generates datasets for training the Blackjack strategy model.
    """
    
    ACTION_TO_IDX = {
        Action.HIT: 0,
        Action.STAND: 1,
        Action.DOUBLE: 2,
        Action.SPLIT: 3
    }
    
    # String version for mapping from action.value strings
    ACTION_STR_TO_IDX = {
        "hit": 0,
        "stand": 1,
        "double": 2,
        "split": 3
    }
    
    IDX_TO_ACTION = {v: k for k, v in ACTION_TO_IDX.items()}
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the dataset generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def generate_basic_strategy_dataset(self) -> pd.DataFrame:
        """
        Generate dataset from basic strategy table.
        
        Returns:
            DataFrame with all basic strategy states and optimal actions
        """
        states = BasicStrategy.get_all_states()
        return pd.DataFrame(states)
    
    def generate_augmented_dataset(
        self,
        num_samples: int = 10000,
        include_noise: bool = False,
        noise_ratio: float = 0.05
    ) -> pd.DataFrame:
        """
        Generate augmented dataset with random game states.
        
        Args:
            num_samples: Number of additional samples to generate
            include_noise: Whether to include some label noise
            noise_ratio: Fraction of labels to flip if noise enabled
            
        Returns:
            DataFrame with augmented samples
        """
        # Start with basic strategy
        base_df = self.generate_basic_strategy_dataset()
        samples = base_df.to_dict('records')
        
        # Generate additional samples
        for _ in range(num_samples):
            sample = self._generate_random_state()
            samples.append(sample)
        
        df = pd.DataFrame(samples)
        
        # Add noise if requested
        if include_noise and noise_ratio > 0:
            df = self._add_label_noise(df, noise_ratio)
        
        return df
    
    def _generate_random_state(self) -> Dict:
        """
        Generate a random valid game state with optimal action.
        
        Returns:
            Dictionary with state features and optimal action
        """
        # Randomly decide if this is a pair, soft, or hard hand
        state_type = random.choices(
            ['pair', 'soft', 'hard'],
            weights=[0.1, 0.2, 0.7]
        )[0]
        
        if state_type == 'pair':
            # Generate a pair
            pair_value = random.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
            dealer_upcard = random.randint(2, 11)
            
            if pair_value == 11:  # Aces
                player_total = 12
                is_soft = True
            else:
                player_total = pair_value * 2
                is_soft = False
            
            is_pair = True
            
        elif state_type == 'soft':
            # Generate a soft hand (has an ace counted as 11)
            # Soft totals range from 13 (A,2) to 21 (A,10)
            player_total = random.randint(13, 21)
            dealer_upcard = random.randint(2, 11)
            is_soft = True
            is_pair = False
            pair_value = 0
            
        else:
            # Generate a hard hand
            player_total = random.randint(4, 21)
            dealer_upcard = random.randint(2, 11)
            is_soft = False
            is_pair = False
            pair_value = 0
        
        # Get optimal action from basic strategy
        hand = self._create_hand(player_total, is_soft, is_pair, pair_value)
        dealer_card = self._create_dealer_card(dealer_upcard)
        
        optimal_action = BasicStrategy.get_action(
            hand, 
            dealer_card,
            can_double=True,
            can_split=is_pair
        )
        
        return {
            'player_total': player_total,
            'dealer_upcard': dealer_upcard,
            'is_soft': int(is_soft),
            'is_pair': int(is_pair),
            'pair_value': pair_value if is_pair else 0,
            'optimal_action': optimal_action.value
        }
    
    def _create_hand(
        self, 
        total: int, 
        is_soft: bool, 
        is_pair: bool,
        pair_value: int
    ) -> Hand:
        """Create a hand with the specified properties."""
        hand = Hand()
        
        if is_pair:
            # Create pair
            if pair_value == 11:
                hand.add_card(Card(Rank.ACE, Suit.SPADES))
                hand.add_card(Card(Rank.ACE, Suit.HEARTS))
            elif pair_value == 10:
                hand.add_card(Card(Rank.TEN, Suit.SPADES))
                hand.add_card(Card(Rank.TEN, Suit.HEARTS))
            else:
                for rank in Rank:
                    if rank.value == pair_value:
                        hand.add_card(Card(rank, Suit.SPADES))
                        hand.add_card(Card(rank, Suit.HEARTS))
                        break
        elif is_soft:
            # Create soft hand (ace + another card)
            hand.add_card(Card(Rank.ACE, Suit.SPADES))
            other_value = total - 11  # The non-ace card value
            if other_value == 10:
                hand.add_card(Card(Rank.TEN, Suit.HEARTS))
            elif other_value >= 2 and other_value <= 9:
                for rank in Rank:
                    if rank.value == other_value:
                        hand.add_card(Card(rank, Suit.HEARTS))
                        break
        else:
            # Create hard hand
            if total <= 10:
                hand.add_card(Card(Rank.TEN, Suit.SPADES))
                if total >= 2:
                    for rank in Rank:
                        if rank.value == total - 10:
                            hand.add_card(Card(rank, Suit.HEARTS))
                            break
            else:
                # Two cards that sum to total
                card1 = min(10, total - 2)
                card2 = total - card1
                if card2 > 10:
                    card2 = 10
                    card1 = total - card2
                
                for rank in Rank:
                    if rank.value == card1:
                        hand.add_card(Card(rank, Suit.SPADES))
                        break
                for rank in Rank:
                    if rank.value == card2:
                        hand.add_card(Card(rank, Suit.HEARTS))
                        break
        
        return hand
    
    def _create_dealer_card(self, value: int) -> Card:
        """Create a dealer upcard with the specified value."""
        if value == 11:
            return Card(Rank.ACE, Suit.CLUBS)
        elif value == 10:
            return Card(Rank.TEN, Suit.CLUBS)
        else:
            for rank in Rank:
                if rank.value == value:
                    return Card(rank, Suit.CLUBS)
        return Card(Rank.TEN, Suit.CLUBS)
    
    def _add_label_noise(self, df: pd.DataFrame, noise_ratio: float) -> pd.DataFrame:
        """Add label noise to a fraction of samples."""
        df = df.copy()
        n_noise = int(len(df) * noise_ratio)
        noise_indices = np.random.choice(df.index, n_noise, replace=False)
        
        actions = ['hit', 'stand', 'double', 'split']
        
        for idx in noise_indices:
            current = df.loc[idx, 'optimal_action']
            other_actions = [a for a in actions if a != current]
            df.loc[idx, 'optimal_action'] = random.choice(other_actions)
        
        return df
    
    def prepare_for_training(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare dataset for model training.
        
        Args:
            df: DataFrame with game states
            test_size: Fraction for test set
            val_size: Fraction for validation set
            
        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        # Feature columns
        feature_cols = ['player_total', 'dealer_upcard', 'is_soft', 'is_pair', 'pair_value']
        
        X = df[feature_cols].values.astype(np.float32)
        
        # Normalize features
        X[:, 0] = X[:, 0] / 21.0  # player_total
        X[:, 1] = X[:, 1] / 11.0  # dealer_upcard
        X[:, 4] = X[:, 4] / 11.0  # pair_value
        
        # Encode labels - use string mapping since data contains action.value strings
        y = df['optimal_action'].map(self.ACTION_STR_TO_IDX).values.astype(np.int64)
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Split
        n_test = int(len(X) * test_size)
        n_val = int(len(X) * val_size)
        
        X_test = X[:n_test]
        y_test = y[:n_test]
        
        X_val = X[n_test:n_test + n_val]
        y_val = y[n_test:n_test + n_val]
        
        X_train = X[n_test + n_val:]
        y_train = y[n_test + n_val:]
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def create_dataloaders(
        self,
        df: pd.DataFrame,
        batch_size: int = 64,
        test_size: float = 0.2,
        val_size: float = 0.1
    ):
        """
        Create PyTorch DataLoaders for training.
        
        Args:
            df: DataFrame with game states
            batch_size: Batch size for training
            test_size: Fraction for test set
            val_size: Fraction for validation set
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        
        X_train, y_train, X_val, y_val, X_test, y_test = self.prepare_for_training(
            df, test_size, val_size
        )
        
        # Create tensors
        X_train_t = torch.tensor(X_train)
        y_train_t = torch.tensor(y_train)
        X_val_t = torch.tensor(X_val)
        y_val_t = torch.tensor(y_val)
        X_test_t = torch.tensor(X_test)
        y_test_t = torch.tensor(y_test)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_t, y_train_t)
        val_dataset = TensorDataset(X_val_t, y_val_t)
        test_dataset = TensorDataset(X_test_t, y_test_t)
        
        # Create loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)
        
        return train_loader, val_loader, test_loader


def get_action_probabilities(state: Dict) -> Dict[Action, float]:
    """
    Get theoretical action probabilities for a state.
    Based on basic strategy - deterministic but useful for analysis.
    
    Args:
        state: Game state dictionary
        
    Returns:
        Dictionary mapping actions to probabilities
    """
    hand = Hand()
    # Reconstruct hand from state...
    # This is a simplified version
    
    return {
        Action.HIT: 0.25,
        Action.STAND: 0.25,
        Action.DOUBLE: 0.25,
        Action.SPLIT: 0.25
    }