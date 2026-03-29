"""
Blackjack game engine for simulation.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum
from copy import deepcopy

from .cards import Deck, Hand, Card


class Action(Enum):
    """Possible actions in Blackjack."""
    HIT = "hit"
    STAND = "stand"
    DOUBLE = "double"
    SPLIT = "split"


class GameResult(Enum):
    """Possible outcomes of a Blackjack round."""
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"
    BLACKJACK = "blackjack"
    BUST = "bust"
    SURRENDER = "surrender"


@dataclass
class GameState:
    """
    Represents the current state of a Blackjack game.
    Used for ML model input and state tracking.
    """
    player_hand: Hand
    dealer_upcard: Card
    dealer_downcard: Optional[Card] = None
    
    @property
    def player_total(self) -> int:
        """Player's hand total."""
        return self.player_hand.value
    
    @property
    def is_soft(self) -> bool:
        """Whether player's hand is soft."""
        return self.player_hand.is_soft
    
    @property
    def is_pair(self) -> bool:
        """Whether player's hand is a pair."""
        return self.player_hand.is_pair
    
    @property
    def pair_value(self) -> Optional[int]:
        """Value of pair if applicable."""
        return self.player_hand.pair_rank
    
    @property
    def dealer_upcard_value(self) -> int:
        """Dealer's visible card value."""
        return self.dealer_upcard.value
    
    def to_features(self) -> Dict[str, Any]:
        """
        Convert game state to feature dictionary for ML.
        
        Returns:
            Dictionary with features for the model
        """
        return {
            'player_total': self.player_total,
            'dealer_upcard': self.dealer_upcard_value,
            'is_soft': int(self.is_soft),
            'is_pair': int(self.is_pair),
            'pair_value': self.pair_value if self.pair_value else 0,
            'can_double': int(self.player_hand.can_double()),
            'can_split': int(self.player_hand.can_split()),
        }
    
    def to_tuple(self) -> Tuple:
        """
        Convert to hashable tuple for state tracking.
        
        Returns:
            Tuple representation of state
        """
        return (
            self.player_total,
            self.dealer_upcard_value,
            self.is_soft,
            self.pair_value if self.pair_value else 0
        )


@dataclass
class RoundResult:
    """
    Results from a completed Blackjack round.
    """
    initial_state: GameState
    actions_taken: List[Action]
    final_player_value: int
    dealer_value: int
    result: GameResult
    bet: float
    payout: float
    player_blackjack: bool = False
    dealer_blackjack: bool = False
    
    @property
    def net_gain(self) -> float:
        """Net gain/loss from the round."""
        return self.payout - self.bet


@dataclass
class SessionStats:
    """
    Statistics for a playing session.
    """
    hands_played: int = 0
    wins: int = 0
    losses: int = 0
    pushes: int = 0
    blackjacks: int = 0
    busts: int = 0
    total_bet: float = 0.0
    total_payout: float = 0.0
    action_counts: Dict[Action, int] = field(default_factory=dict)
    
    @property
    def net_gain(self) -> float:
        """Total net gain/loss."""
        return self.total_payout - self.total_bet
    
    @property
    def win_rate(self) -> float:
        """Win rate percentage."""
        if self.hands_played == 0:
            return 0.0
        return self.wins / self.hands_played * 100
    
    @property
    def roi(self) -> float:
        """Return on investment percentage."""
        if self.total_bet == 0:
            return 0.0
        return (self.net_gain / self.total_bet) * 100
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'hands_played': self.hands_played,
            'wins': self.wins,
            'losses': self.losses,
            'pushes': self.pushes,
            'blackjacks': self.blackjacks,
            'busts': self.busts,
            'total_bet': self.total_bet,
            'total_payout': self.total_payout,
            'net_gain': self.net_gain,
            'win_rate': self.win_rate,
            'roi': self.roi,
            'action_counts': {a.value: c for a, c in self.action_counts.items()}
        }


class BlackjackEngine:
    """
    Blackjack game engine for running simulations.
    Implements standard casino Blackjack rules.
    """
    
    def __init__(
        self,
        num_decks: int = 6,
        blackjack_pays: float = 1.5,
        dealer_hits_soft_17: bool = False,
        double_after_split: bool = True,
        max_split_hands: int = 4,
        late_surrender: bool = False
    ):
        """
        Initialize the Blackjack engine.
        
        Args:
            num_decks: Number of decks in the shoe
            blackjack_pays: Payout ratio for blackjack (1.5 = 3:2)
            dealer_hits_soft_17: Whether dealer hits on soft 17
            double_after_split: Allow doubling after splitting
            max_split_hands: Maximum number of split hands allowed
            late_surrender: Allow late surrender
        """
        self.deck = Deck(num_decks=num_decks)
        self.blackjack_pays = blackjack_pays
        self.dealer_hits_soft_17 = dealer_hits_soft_17
        self.double_after_split = double_after_split
        self.max_split_hands = max_split_hands
        self.late_surrender = late_surrender
        
    def _deal_card(self) -> Card:
        """Deal a card, reshuffling if necessary."""
        if self.deck.cards_remaining < 10:
            self.deck.reset()
        return self.deck.deal()
    
    def _dealer_play(self, dealer_hand: Hand) -> Hand:
        """
        Execute dealer's play strategy (hit until 17+).
        
        Args:
            dealer_hand: Dealer's starting hand
            
        Returns:
            Dealer's final hand
        """
        while True:
            value = dealer_hand.value
            
            # Dealer stands on 17+
            if value > 17:
                break
            elif value == 17:
                # Hit soft 17 if rule is enabled
                if self.dealer_hits_soft_17 and dealer_hand.is_soft:
                    dealer_hand.add_card(self._deal_card())
                else:
                    break
            else:
                # Hit on 16 or less
                dealer_hand.add_card(self._deal_card())
        
        return dealer_hand
    
    def _get_valid_actions(
        self, 
        hand: Hand, 
        has_split: bool = False,
        bet_doubled: bool = False
    ) -> List[Action]:
        """
        Get valid actions for the current hand.
        
        Args:
            hand: Current player hand
            has_split: Whether player has already split
            bet_doubled: Whether bet has been doubled
            
        Returns:
            List of valid actions
        """
        actions = [Action.HIT, Action.STAND]
        
        # Can only double on initial two cards
        if hand.can_double() and not bet_doubled:
            # Check double after split rule
            if has_split and not self.double_after_split:
                pass
            else:
                actions.append(Action.DOUBLE)
        
        # Can only split pairs, limited by max splits
        if hand.can_split() and not has_split or (has_split and self.max_split_hands > 2):
            actions.append(Action.SPLIT)
        
        return actions
    
    def play_round(
        self, 
        bet: float = 1.0,
        player_strategy: Optional[callable] = None,
        record_states: bool = True
    ) -> RoundResult:
        """
        Play a single round of Blackjack.
        
        Args:
            bet: Initial bet amount
            player_strategy: Function(game_state, valid_actions) -> action
                           If None, uses basic strategy
            record_states: Whether to record game states
            
        Returns:
            RoundResult with round details
        """
        # Deal initial cards
        player_hand = Hand()
        dealer_hand = Hand()
        
        player_hand.add_card(self._deal_card())
        dealer_hand.add_card(self._deal_card())
        player_hand.add_card(self._deal_card())
        dealer_hand.add_card(self._deal_card())
        
        # Record initial state
        initial_state = GameState(
            player_hand=deepcopy(player_hand),
            dealer_upcard=dealer_hand.cards[0],
            dealer_downcard=dealer_hand.cards[1]
        )
        
        actions_taken: List[Action] = []
        current_bet = bet
        has_split = False
        
        # Check for blackjacks
        player_bj = player_hand.is_blackjack
        dealer_bj = dealer_hand.is_blackjack
        
        if player_bj or dealer_bj:
            # Round ends immediately
            if player_bj and dealer_bj:
                result = GameResult.PUSH
                payout = current_bet
            elif player_bj:
                result = GameResult.BLACKJACK
                payout = current_bet * (1 + self.blackjack_pays)
            else:
                result = GameResult.LOSS
                payout = 0.0
            
            return RoundResult(
                initial_state=initial_state,
                actions_taken=actions_taken,
                final_player_value=player_hand.value,
                dealer_value=dealer_hand.value,
                result=result,
                bet=current_bet,
                payout=payout,
                player_blackjack=player_bj,
                dealer_blackjack=dealer_bj
            )
        
        # Player's turn
        final_hands = self._play_player_hand(
            player_hand, 
            dealer_hand.cards[0],
            current_bet,
            player_strategy,
            actions_taken,
            has_split
        )
        
        # Resolve all player hands
        total_payout = 0.0
        total_bet = 0.0
        final_values = []
        
        for hand, hand_bet in final_hands:
            total_bet += hand_bet
            
            if hand.is_busted:
                # Player busts
                total_payout += 0.0
                final_values.append(hand.value)
                result = GameResult.BUST
            else:
                # Dealer plays
                dealer_final = self._dealer_play(deepcopy(dealer_hand))
                final_values.append(hand.value)
                
                # Determine winner
                if dealer_final.is_busted:
                    total_payout += hand_bet * 2
                    result = GameResult.WIN
                elif hand.value > dealer_final.value:
                    total_payout += hand_bet * 2
                    result = GameResult.WIN
                elif hand.value < dealer_final.value:
                    total_payout += 0.0
                    result = GameResult.LOSS
                else:
                    total_payout += hand_bet
                    result = GameResult.PUSH
        
        dealer_final = self._dealer_play(deepcopy(dealer_hand))
        
        return RoundResult(
            initial_state=initial_state,
            actions_taken=actions_taken,
            final_player_value=final_values[0] if final_values else player_hand.value,
            dealer_value=dealer_final.value,
            result=result,
            bet=total_bet,
            payout=total_payout,
            player_blackjack=player_bj,
            dealer_blackjack=dealer_bj
        )
    
    def _play_player_hand(
        self,
        hand: Hand,
        dealer_upcard: Card,
        bet: float,
        strategy: Optional[callable],
        actions_taken: List[Action],
        has_split: bool
    ) -> List[Tuple[Hand, float]]:
        """
        Play out a player hand according to strategy.
        
        Returns:
            List of (hand, bet) tuples (multiple if split)
        """
        current_hand = hand
        current_bet = bet
        bet_doubled = False
        
        while True:
            # Get valid actions
            valid_actions = self._get_valid_actions(
                current_hand, 
                has_split=has_split,
                bet_doubled=bet_doubled
            )
            
            # Get action from strategy
            if strategy is None:
                action = self._default_strategy(current_hand, dealer_upcard, valid_actions)
            else:
                state = GameState(
                    player_hand=deepcopy(current_hand),
                    dealer_upcard=dealer_upcard
                )
                action = strategy(state, valid_actions)
            
            actions_taken.append(action)
            
            if action == Action.STAND:
                return [(current_hand, current_bet)]
            
            elif action == Action.HIT:
                current_hand.add_card(self._deal_card())
                if current_hand.is_busted:
                    return [(current_hand, current_bet)]
                bet_doubled = False  # Can't double after hitting
            
            elif action == Action.DOUBLE:
                current_bet *= 2
                current_hand.add_card(self._deal_card())
                return [(current_hand, current_bet)]
            
            elif action == Action.SPLIT:
                # Split the hand
                hand1, hand2 = current_hand.split()
                has_split = True
                
                # Deal one card to each hand
                hand1.add_card(self._deal_card())
                hand2.add_card(self._deal_card())
                
                # Play out each hand
                results = []
                for h in [hand1, hand2]:
                    sub_actions = []
                    sub_results = self._play_player_hand(
                        h, dealer_upcard, bet, strategy, sub_actions, has_split
                    )
                    actions_taken.extend(sub_actions)
                    results.extend(sub_results)
                
                return results
        
        return [(current_hand, current_bet)]
    
    def _default_strategy(
        self, 
        hand: Hand, 
        dealer_upcard: Card,
        valid_actions: List[Action]
    ) -> Action:
        """
        Default player strategy (basic strategy simplified).
        """
        player_total = hand.value
        dealer_value = dealer_upcard.value
        
        # Simplified basic strategy
        if hand.is_soft:
            # Soft hand strategy
            if player_total >= 19:
                return Action.STAND
            elif player_total == 18:
                if dealer_value >= 9:
                    return Action.HIT
                return Action.STAND
            else:
                return Action.HIT
        else:
            # Hard hand strategy
            if player_total >= 17:
                return Action.STAND
            elif player_total >= 13:
                if dealer_value <= 6:
                    return Action.STAND
                return Action.HIT
            elif player_total == 12:
                if dealer_value >= 4 and dealer_value <= 6:
                    return Action.STAND
                return Action.HIT
            elif player_total == 11:
                if Action.DOUBLE in valid_actions:
                    return Action.DOUBLE
                return Action.HIT
            elif player_total == 10:
                if dealer_value <= 9 and Action.DOUBLE in valid_actions:
                    return Action.DOUBLE
                return Action.HIT
            elif player_total == 9:
                if dealer_value >= 3 and dealer_value <= 6 and Action.DOUBLE in valid_actions:
                    return Action.DOUBLE
                return Action.HIT
            else:
                return Action.HIT
    
    def run_session(
        self,
        num_hands: int,
        bet: float = 1.0,
        player_strategy: Optional[callable] = None,
        record_all_rounds: bool = True
    ) -> Tuple[SessionStats, List[RoundResult]]:
        """
        Run a session of multiple hands.
        
        Args:
            num_hands: Number of hands to play
            bet: Bet per hand
            player_strategy: Strategy function
            record_all_rounds: Whether to record all round results
            
        Returns:
            Tuple of (SessionStats, List of RoundResults)
        """
        stats = SessionStats()
        rounds = []
        
        for _ in range(num_hands):
            result = self.play_round(bet, player_strategy)
            
            # Update stats
            stats.hands_played += 1
            stats.total_bet += result.bet
            stats.total_payout += result.payout
            
            if result.result == GameResult.WIN:
                stats.wins += 1
            elif result.result == GameResult.LOSS:
                stats.losses += 1
            elif result.result == GameResult.PUSH:
                stats.pushes += 1
            elif result.result == GameResult.BLACKJACK:
                stats.blackjacks += 1
                stats.wins += 1  # Count blackjack as win
            elif result.result == GameResult.BUST:
                stats.busts += 1
                stats.losses += 1  # Count bust as loss
            
            for action in result.actions_taken:
                stats.action_counts[action] = stats.action_counts.get(action, 0) + 1
            
            if record_all_rounds:
                rounds.append(result)
        
        return stats, rounds