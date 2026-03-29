"""
Neural network model for Blackjack strategy prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..game import Action


class BlackjackStrategyNet(nn.Module):
    """
    Feedforward neural network for Blackjack strategy prediction.
    Predicts optimal action (hit, stand, double, split) from game state.
    """
    
    def __init__(
        self,
        input_size: int = 5,
        hidden_sizes: List[int] = [128, 64, 32],
        num_classes: int = 4,
        dropout_rate: float = 0.2
    ):
        """
        Initialize the network.
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            num_classes: Number of output classes (actions)
            dropout_rate: Dropout probability
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Linear(prev_size, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        x = self.hidden_layers(x)
        x = self.output_layer(x)
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predicted class indices.
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted class indices
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class probabilities.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability distribution over classes
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_action(
        self,
        player_total: int,
        dealer_upcard: int,
        is_soft: bool,
        is_pair: bool,
        pair_value: int = 0
    ) -> Action:
        """
        Get predicted action for a game state.
        
        Args:
            player_total: Player's hand total
            dealer_upcard: Dealer's visible card value
            is_soft: Whether hand is soft
            is_pair: Whether hand is a pair
            pair_value: Value of pair cards if applicable
            
        Returns:
            Predicted optimal action
        """
        # Normalize features
        features = np.array([
            player_total / 21.0,
            dealer_upcard / 11.0,
            float(is_soft),
            float(is_pair),
            pair_value / 11.0
        ], dtype=np.float32)
        
        x = torch.tensor(features).unsqueeze(0)
        
        self.eval()
        with torch.no_grad():
            pred_idx = self.predict(x).item()
        
        # Map index to action
        idx_to_action = {0: Action.HIT, 1: Action.STAND, 2: Action.DOUBLE, 3: Action.SPLIT}
        return idx_to_action[pred_idx]


class BlackjackStrategyModel:
    """
    Wrapper class for the Blackjack strategy model.
    Handles training, evaluation, and serialization.
    """
    
    ACTION_TO_IDX = {
        Action.HIT: 0,
        Action.STAND: 1,
        Action.DOUBLE: 2,
        Action.SPLIT: 3
    }
    
    IDX_TO_ACTION = {v: k for k, v in ACTION_TO_IDX.items()}
    
    def __init__(
        self,
        hidden_sizes: List[int] = [128, 64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        device: Optional[str] = None
    ):
        """
        Initialize the model wrapper.
        
        Args:
            hidden_sizes: Hidden layer sizes
            dropout_rate: Dropout probability
            learning_rate: Learning rate for optimizer
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = BlackjackStrategyNet(
            hidden_sizes=hidden_sizes,
            dropout_rate=dropout_rate
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        self.training_history: List[Dict] = []
    
    def train_epoch(
        self,
        train_loader,
        val_loader=None
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
        
        metrics = {
            'train_loss': total_loss / total,
            'train_accuracy': correct / total
        }
        
        # Validation
        if val_loader is not None:
            val_metrics = self.evaluate(val_loader)
            metrics['val_loss'] = val_metrics['loss']
            metrics['val_accuracy'] = val_metrics['accuracy']
        
        self.training_history.append(metrics)
        return metrics
    
    def train(
        self,
        train_loader,
        val_loader=None,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            verbose: Whether to print progress
            
        Returns:
            Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            metrics = self.train_epoch(train_loader, val_loader)
            
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}/{epochs}: "
                msg += f"Train Loss={metrics['train_loss']:.4f}, "
                msg += f"Train Acc={metrics['train_accuracy']:.4f}"
                if 'val_loss' in metrics:
                    msg += f", Val Loss={metrics['val_loss']:.4f}, "
                    msg += f"Val Acc={metrics['val_accuracy']:.4f}"
                print(msg)
            
            # Early stopping
            if val_loader is not None:
                if metrics['val_loss'] < best_val_loss:
                    best_val_loss = metrics['val_loss']
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch + 1}")
                        break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return self.training_history
    
    def evaluate(self, data_loader) -> Dict[str, float]:
        """
        Evaluate the model.
        
        Args:
            data_loader: Data loader for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                
                total_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
        
        return {
            'loss': total_loss / total,
            'accuracy': correct / total,
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels)
        }
    
    def get_action(
        self,
        player_total: int,
        dealer_upcard: int,
        is_soft: bool,
        is_pair: bool,
        pair_value: int = 0,
        valid_actions: Optional[List[Action]] = None
    ) -> Action:
        """
        Get predicted action for a game state.
        
        Args:
            player_total: Player's hand total
            dealer_upcard: Dealer's visible card value
            is_soft: Whether hand is soft
            is_pair: Whether hand is a pair
            pair_value: Value of pair cards if applicable
            valid_actions: List of valid actions (to filter invalid ones)
            
        Returns:
            Predicted optimal action
        """
        action = self.model.get_action(
            player_total, dealer_upcard, is_soft, is_pair, pair_value
        )
        
        # If action not valid, return best valid alternative
        if valid_actions is not None and action not in valid_actions:
            # Get probabilities and pick best valid
            features = np.array([
                player_total / 21.0,
                dealer_upcard / 11.0,
                float(is_soft),
                float(is_pair),
                pair_value / 11.0
            ], dtype=np.float32)
            
            x = torch.tensor(features).unsqueeze(0).to(self.device)
            
            self.model.eval()
            with torch.no_grad():
                probs = self.model.predict_proba(x).cpu().numpy()[0]
            
            # Sort by probability and pick best valid
            sorted_indices = np.argsort(probs)[::-1]
            for idx in sorted_indices:
                candidate = self.IDX_TO_ACTION[idx]
                if candidate in valid_actions:
                    return candidate
        
        return action
    
    def create_strategy_function(self) -> callable:
        """
        Create a strategy function compatible with BlackjackEngine.
        
        Returns:
            Function(game_state, valid_actions) -> action
        """
        def strategy_func(game_state, valid_actions):
            return self.get_action(
                player_total=game_state.player_total,
                dealer_upcard=game_state.dealer_upcard_value,
                is_soft=game_state.is_soft,
                is_pair=game_state.is_pair,
                pair_value=game_state.pair_value or 0,
                valid_actions=valid_actions
            )
        
        return strategy_func
    
    def save(self, filepath: str) -> None:
        """
        Save model to file.
        
        Args:
            filepath: Path to save file
        """
        torch.save({
            'model_state': self.model.state_dict(),
            'hidden_sizes': self.hidden_sizes,
            'dropout_rate': self.dropout_rate,
            'training_history': self.training_history
        }, filepath)
    
    def load(self, filepath: str) -> None:
        """
        Load model from file.
        
        Args:
            filepath: Path to model file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.hidden_sizes = checkpoint['hidden_sizes']
        self.dropout_rate = checkpoint['dropout_rate']
        self.training_history = checkpoint.get('training_history', [])
        
        self.model = BlackjackStrategyNet(
            hidden_sizes=self.hidden_sizes,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
    
    def get_hyperparameters(self) -> Dict:
        """Get model hyperparameters."""
        return {
            'hidden_sizes': self.hidden_sizes,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate
        }
    
    def get_metrics(self) -> Dict:
        """Get training metrics."""
        if not self.training_history:
            return {}
        
        last = self.training_history[-1]
        return {
            'final_train_loss': last.get('train_loss'),
            'final_train_accuracy': last.get('train_accuracy'),
            'final_val_loss': last.get('val_loss'),
            'final_val_accuracy': last.get('val_accuracy'),
            'total_epochs': len(self.training_history)
        }