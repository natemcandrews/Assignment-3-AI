"""
Card and Deck representation for Blackjack.
"""
from dataclasses import dataclass
from typing import List, Optional
import random
from enum import Enum


class Suit(Enum):
    """Card suits."""
    HEARTS = "hearts"
    DIAMONDS = "diamonds"
    CLUBS = "clubs"
    SPADES = "spades"


class Rank(Enum):
    """Card ranks with their values."""
    TWO = (2, "2")
    THREE = (3, "3")
    FOUR = (4, "4")
    FIVE = (5, "5")
    SIX = (6, "6")
    SEVEN = (7, "7")
    EIGHT = (8, "8")
    NINE = (9, "9")
    TEN = (10, "10")
    JACK = (10, "J")
    QUEEN = (10, "Q")
    KING = (10, "K")
    ACE = (11, "A")
    
    def __init__(self, card_value: int, symbol: str):
        self._card_value = card_value
        self._symbol = symbol
    
    @property
    def card_value(self) -> int:
        """Get the card's numeric value."""
        return self._card_value
    
    @property
    def symbol(self) -> str:
        """Get the card's display symbol."""
        return self._symbol


@dataclass
class Card:
    """Represents a playing card."""
    rank: Rank
    suit: Suit
    
    @property
    def value(self) -> int:
        """Get the card's value."""
        return self.rank.card_value
    
    @property
    def is_ace(self) -> bool:
        """Check if card is an ace."""
        return self.rank == Rank.ACE
    
    def __repr__(self) -> str:
        return f"{self.rank.symbol}{self.suit.value[0].upper()}"
    
    def __hash__(self):
        return hash((self.rank, self.suit))
    
    def __eq__(self, other):
        if not isinstance(other, Card):
            return False
        return self.rank == other.rank and self.suit == other.suit


class Deck:
    """
    Represents a deck of cards for Blackjack.
    Supports multiple decks (shoe) as used in casinos.
    """
    
    def __init__(self, num_decks: int = 6, shuffle: bool = True):
        """
        Initialize a shoe of decks.
        
        Args:
            num_decks: Number of 52-card decks in the shoe
            shuffle: Whether to shuffle on initialization
        """
        self.num_decks = num_decks
        self._cards: List[Card] = []
        self._dealt: List[Card] = []
        self._build_deck()
        if shuffle:
            self.shuffle()
    
    def _build_deck(self) -> None:
        """Build the shoe with all cards."""
        self._cards = []
        for _ in range(self.num_decks):
            for suit in Suit:
                for rank in Rank:
                    self._cards.append(Card(rank, suit))
    
    def shuffle(self) -> None:
        """Shuffle the remaining cards in the deck."""
        random.shuffle(self._cards)
    
    def reset(self, shuffle: bool = True) -> None:
        """Reset the deck to full shoe."""
        self._cards.extend(self._dealt)
        self._dealt = []
        if shuffle:
            self.shuffle()
    
    def deal(self) -> Card:
        """
        Deal one card from the deck.
        
        Returns:
            Card: The dealt card
            
        Raises:
            ValueError: If deck is empty
        """
        if not self._cards:
            raise ValueError("Deck is empty - call reset() to reshuffle")
        
        card = self._cards.pop()
        self._dealt.append(card)
        return card
    
    @property
    def cards_remaining(self) -> int:
        """Number of cards left in the deck."""
        return len(self._cards)
    
    @property
    def penetration(self) -> float:
        """Percentage of deck that has been dealt."""
        total = len(self._cards) + len(self._dealt)
        if total == 0:
            return 0.0
        return len(self._dealt) / total


class Hand:
    """
    Represents a Blackjack hand.
    Handles value calculation with soft/hard aces.
    """
    
    def __init__(self, cards: Optional[List[Card]] = None):
        """Initialize a hand with optional cards."""
        self._cards: List[Card] = cards if cards else []
    
    def add_card(self, card: Card) -> None:
        """Add a card to the hand."""
        self._cards.append(card)
    
    @property
    def cards(self) -> List[Card]:
        """Get the cards in the hand."""
        return self._cards.copy()
    
    @property
    def value(self) -> int:
        """
        Calculate the hand's value.
        Aces count as 11 unless that would bust, then 1.
        """
        total = 0
        aces = 0
        
        for card in self._cards:
            total += card.value
            if card.is_ace:
                aces += 1
        
        # Adjust for aces
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        
        return total
    
    @property
    def is_soft(self) -> bool:
        """
        Check if hand is 'soft' (contains an ace counted as 11).
        A hand is soft if counting an ace as 11 doesn't bust.
        """
        total = 0
        aces = 0
        
        for card in self._cards:
            total += card.value
            if card.is_ace:
                aces += 1
        
        # Check if we have an ace being counted as 11
        while aces > 0:
            if total <= 21:
                return True
            total -= 10
            aces -= 1
        
        return False
    
    @property
    def is_hard(self) -> bool:
        """Check if hand is 'hard' (no ace counted as 11)."""
        return not self.is_soft
    
    @property
    def is_busted(self) -> bool:
        """Check if hand value exceeds 21."""
        return self.value > 21
    
    @property
    def is_blackjack(self) -> bool:
        """Check if hand is a natural blackjack (21 with 2 cards)."""
        return len(self._cards) == 2 and self.value == 21
    
    @property
    def is_pair(self) -> bool:
        """Check if hand consists of a pair (same rank)."""
        if len(self._cards) != 2:
            return False
        return self._cards[0].rank == self._cards[1].rank
    
    @property
    def pair_rank(self) -> Optional[int]:
        """Get the value of the pair if hand is a pair, else None."""
        if self.is_pair:
            return self._cards[0].value
        return None
    
    @property
    def num_cards(self) -> int:
        """Number of cards in hand."""
        return len(self._cards)
    
    def can_split(self) -> bool:
        """Check if hand can be split."""
        return self.is_pair and len(self._cards) == 2
    
    def can_double(self) -> bool:
        """Check if hand can be doubled down."""
        return len(self._cards) == 2
    
    def split(self) -> tuple['Hand', 'Hand']:
        """
        Split the hand into two hands.
        
        Returns:
            Tuple of two new hands, each with one card
            
        Raises:
            ValueError: If hand cannot be split
        """
        if not self.can_split():
            raise ValueError("Hand cannot be split")
        
        return Hand([self._cards[0]]), Hand([self._cards[1]])
    
    def __repr__(self) -> str:
        cards_str = ", ".join(str(c) for c in self._cards)
        soft_str = "soft" if self.is_soft else "hard"
        return f"Hand({cards_str}) [{soft_str} {self.value}]"
    
    def __eq__(self, other):
        if not isinstance(other, Hand):
            return False
        return self._cards == other._cards


def create_hand_from_values(*values: int) -> Hand:
    """
    Create a hand from card values (for testing/simulation).
    Values 2-10 are face value, 11 is ace.
    
    Args:
        *values: Card values
        
    Returns:
        Hand with cards of given values
    """
    hand = Hand()
    for val in values:
        if val == 11:
            hand.add_card(Card(Rank.ACE, Suit.SPADES))
        elif val == 10:
            hand.add_card(Card(Rank.TEN, Suit.SPADES))
        else:
            # Find matching rank
            for rank in Rank:
                if rank.card_value == val:
                    hand.add_card(Card(rank, Suit.SPADES))
                    break
    return hand