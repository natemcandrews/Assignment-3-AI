"""
Basic Strategy implementation for Blackjack.
This module contains the mathematically optimal strategy tables.
"""
from typing import Dict, Tuple, Optional
from enum import Enum

from ..game import Action, Hand, Card


class BasicStrategy:
    """
    Implements the canonical Blackjack basic strategy.
    Based on mathematically optimal play for standard rules.
    """
    
    # Hard hand strategy: (player_total, dealer_upcard) -> Action
    # Player totals 5-21, Dealer upcards 2-A (11)
    HARD_STRATEGY: Dict[Tuple[int, int], Action] = {}
    
    # Soft hand strategy: (player_total, dealer_upcard) -> Action
    SOFT_STRATEGY: Dict[Tuple[int, int], Action] = {}
    
    # Pair strategy: (pair_value, dealer_upcard) -> Action
    PAIR_STRATEGY: Dict[Tuple[int, int], Action] = {}
    
    @classmethod
    def _initialize_strategies(cls):
        """Initialize the basic strategy tables."""
        if cls.HARD_STRATEGY:
            return  # Already initialized
        
        # Hard totals strategy
        # Format: (player_total, dealer_upcard) -> action
        hard_strategy = {
            # Hard 21 - always stand
            **{(21, d): Action.STAND for d in range(2, 12)},
            
            # Hard 20 - always stand
            **{(20, d): Action.STAND for d in range(2, 12)},
            
            # Hard 19 - always stand
            **{(19, d): Action.STAND for d in range(2, 12)},
            
            # Hard 18
            **{(18, d): Action.STAND for d in range(2, 12)},
            
            # Hard 17 - always stand
            **{(17, d): Action.STAND for d in range(2, 12)},
            
            # Hard 16
            **{(16, d): Action.STAND for d in range(2, 7)},  # Stand vs 2-6
            **{(16, d): Action.HIT for d in range(7, 12)},   # Hit vs 7-A
            
            # Hard 15
            **{(15, d): Action.STAND for d in range(2, 7)},  # Stand vs 2-6
            **{(15, d): Action.HIT for d in range(7, 12)},   # Hit vs 7-A
            
            # Hard 14
            **{(14, d): Action.STAND for d in range(2, 7)},  # Stand vs 2-6
            **{(14, d): Action.HIT for d in range(7, 12)},   # Hit vs 7-A
            
            # Hard 13
            **{(13, d): Action.STAND for d in range(2, 7)},  # Stand vs 2-6
            **{(13, d): Action.HIT for d in range(7, 12)},   # Hit vs 7-A
            
            # Hard 12
            **{(12, d): Action.HIT for d in range(2, 4)},    # Hit vs 2-3
            **{(12, d): Action.STAND for d in range(4, 7)},  # Stand vs 4-6
            **{(12, d): Action.HIT for d in range(7, 12)},   # Hit vs 7-A
            
            # Hard 11 - always double
            **{(11, d): Action.DOUBLE for d in range(2, 12)},
            
            # Hard 10
            **{(10, d): Action.DOUBLE for d in range(2, 10)},  # Double vs 2-9
            **{(10, d): Action.HIT for d in range(10, 12)},    # Hit vs 10-A
            
            # Hard 9
            **{(9, d): Action.HIT for d in [2]},               # Hit vs 2
            **{(9, d): Action.DOUBLE for d in range(3, 7)},    # Double vs 3-6
            **{(9, d): Action.HIT for d in range(7, 12)},      # Hit vs 7-A
            
            # Hard 8 and below - always hit
            **{(h, d): Action.HIT for h in range(4, 9) for d in range(2, 12)},
        }
        
        cls.HARD_STRATEGY = hard_strategy
        
        # Soft totals strategy
        soft_strategy = {
            # Soft 21 (A,A after split or A,10) - stand
            **{(21, d): Action.STAND for d in range(2, 12)},
            
            # Soft 20 (A,9)
            **{(20, d): Action.STAND for d in range(2, 12)},
            
            # Soft 19 (A,8)
            **{(19, d): Action.STAND for d in range(2, 12)},
            
            # Soft 18 (A,7)
            **{(18, d): Action.DOUBLE for d in range(2, 7)},   # Double vs 2-6
            **{(18, d): Action.STAND for d in [7, 8]},         # Stand vs 7-8
            **{(18, d): Action.HIT for d in range(9, 12)},     # Hit vs 9-A
            
            # Soft 17 (A,6)
            **{(17, d): Action.DOUBLE for d in range(2, 7)},   # Double vs 2-6
            **{(17, d): Action.HIT for d in range(7, 12)},     # Hit vs 7-A
            
            # Soft 16 (A,5)
            **{(16, d): Action.DOUBLE for d in range(4, 7)},   # Double vs 4-6
            **{(16, d): Action.HIT for d in [2, 3] + list(range(7, 12))},
            
            # Soft 15 (A,4)
            **{(15, d): Action.DOUBLE for d in range(4, 7)},   # Double vs 4-6
            **{(15, d): Action.HIT for d in [2, 3] + list(range(7, 12))},
            
            # Soft 14 (A,3)
            **{(14, d): Action.DOUBLE for d in range(5, 7)},   # Double vs 5-6
            **{(14, d): Action.HIT for d in list(range(2, 5)) + list(range(7, 12))},
            
            # Soft 13 (A,2)
            **{(13, d): Action.DOUBLE for d in range(5, 7)},   # Double vs 5-6
            **{(13, d): Action.HIT for d in list(range(2, 5)) + list(range(7, 12))},
        }
        
        cls.SOFT_STRATEGY = soft_strategy
        
        # Pair strategy
        pair_strategy = {
            # A,A - always split
            **{(11, d): Action.SPLIT for d in range(2, 12)},
            
            # 10,10 - never split
            **{(10, d): Action.STAND for d in range(2, 12)},
            
            # 9,9
            **{(9, d): Action.SPLIT for d in [2, 3, 4, 5, 6, 8, 9]},
            **{(9, d): Action.STAND for d in [7, 10, 11]},
            
            # 8,8 - always split
            **{(8, d): Action.SPLIT for d in range(2, 12)},
            
            # 7,7
            **{(7, d): Action.SPLIT for d in range(2, 8)},   # Split vs 2-7
            **{(7, d): Action.HIT for d in range(8, 12)},    # Hit vs 8-A
            
            # 6,6
            **{(6, d): Action.SPLIT for d in range(2, 7)},   # Split vs 2-6
            **{(6, d): Action.HIT for d in range(7, 12)},    # Hit vs 7-A
            
            # 5,5 - never split, treat as hard 10
            **{(5, d): Action.DOUBLE for d in range(2, 10)},
            **{(5, d): Action.HIT for d in range(10, 12)},
            
            # 4,4
            **{(4, d): Action.SPLIT for d in [5, 6]},        # Split vs 5-6
            **{(4, d): Action.HIT for d in [2, 3, 4] + list(range(7, 12))},
            
            # 3,3 and 2,2
            **{(3, d): Action.SPLIT for d in range(2, 8)},
            **{(3, d): Action.HIT for d in range(8, 12)},
            
            **{(2, d): Action.SPLIT for d in range(2, 8)},
            **{(2, d): Action.HIT for d in range(8, 12)},
        }
        
        cls.PAIR_STRATEGY = pair_strategy
    
    @classmethod
    def get_action(
        cls, 
        hand: Hand, 
        dealer_upcard: Card,
        can_double: bool = True,
        can_split: bool = True
    ) -> Action:
        """
        Get the optimal action for the given game state.
        
        Args:
            hand: Player's hand
            dealer_upcard: Dealer's visible card
            can_double: Whether doubling is allowed
            can_split: Whether splitting is allowed
            
        Returns:
            Optimal action according to basic strategy
        """
        cls._initialize_strategies()
        
        dealer_value = dealer_upcard.value
        
        # Check for pair first (only with 2 cards)
        if hand.is_pair and hand.num_cards == 2 and can_split:
            pair_value = hand.pair_rank
            action = cls.PAIR_STRATEGY.get((pair_value, dealer_value))
            if action:
                if action == Action.SPLIT and not can_split:
                    # Fall back to hard strategy
                    pass
                else:
                    return action
        
        # Soft hand strategy
        if hand.is_soft:
            action = cls.SOFT_STRATEGY.get((hand.value, dealer_value))
            if action:
                if action == Action.DOUBLE and not can_double:
                    return Action.HIT  # Fall back to hit if can't double
                return action
        
        # Hard hand strategy
        action = cls.HARD_STRATEGY.get((hand.value, dealer_value))
        if action:
            if action == Action.DOUBLE and not can_double:
                return Action.HIT
            return action
        
        # Default to hit if not found (shouldn't happen)
        return Action.HIT
    
    @classmethod
    def get_all_states(cls) -> list:
        """
        Get all possible game states from basic strategy.
        
        Returns:
            List of (player_total, dealer_upcard, is_soft, pair_value, action)
        """
        cls._initialize_strategies()
        
        states = []
        
        # Hard hands
        for (player_total, dealer_upcard), action in cls.HARD_STRATEGY.items():
            states.append({
                'player_total': player_total,
                'dealer_upcard': dealer_upcard,
                'is_soft': False,
                'is_pair': False,
                'pair_value': 0,
                'optimal_action': action.value
            })
        
        # Soft hands
        for (player_total, dealer_upcard), action in cls.SOFT_STRATEGY.items():
            states.append({
                'player_total': player_total,
                'dealer_upcard': dealer_upcard,
                'is_soft': True,
                'is_pair': False,
                'pair_value': 0,
                'optimal_action': action.value
            })
        
        # Pairs
        for (pair_value, dealer_upcard), action in cls.PAIR_STRATEGY.items():
            # Calculate player total for the pair
            if pair_value == 11:  # Aces
                player_total = 12  # A,A = 11 + 1 = 12 (soft)
                is_soft = True
            else:
                player_total = pair_value * 2
                is_soft = False
            
            states.append({
                'player_total': player_total,
                'dealer_upcard': dealer_upcard,
                'is_soft': is_soft,
                'is_pair': True,
                'pair_value': pair_value,
                'optimal_action': action.value
            })
        
        return states


def create_basic_strategy_function():
    """
    Create a strategy function that can be used with BlackjackEngine.
    
    Returns:
        Function that takes (game_state, valid_actions) and returns action
    """
    def basic_strategy_func(game_state, valid_actions):
        hand = game_state.player_hand
        dealer_upcard = game_state.dealer_upcard
        
        can_double = Action.DOUBLE in valid_actions
        can_split = Action.SPLIT in valid_actions
        
        optimal = BasicStrategy.get_action(hand, dealer_upcard, can_double, can_split)
        
        # If optimal action not available, find best alternative
        if optimal not in valid_actions:
            if optimal == Action.DOUBLE:
                return Action.HIT if Action.HIT in valid_actions else Action.STAND
            elif optimal == Action.SPLIT:
                # Fall back to hard strategy for the pair
                return BasicStrategy.get_action(hand, dealer_upcard, can_double=False, can_split=False)
        
        return optimal
    
    return basic_strategy_func