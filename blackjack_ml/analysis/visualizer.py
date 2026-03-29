"""
Analysis and visualization module for Blackjack ML results.
"""
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from ..data.storage import DataStorage
from ..simulation.monte_carlo import SimulationResult
from ..game import Action


class BlackjackAnalyzer:
    """
    Analyzer for Blackjack simulation and model results.
    Generates visualizations and statistical summaries.
    """
    
    def __init__(self, output_dir: str = "analysis_output"):
        """
        Initialize the analyzer.
        
        Args:
            output_dir: Directory to save analysis outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.storage = DataStorage(str(Path(output_dir).parent / "data"))
    
    def analyze_simulation_results(
        self,
        result: SimulationResult,
        save_report: bool = True
    ) -> Dict:
        """
        Analyze simulation results and generate visualizations.
        
        Args:
            result: SimulationResult from Monte Carlo simulation
            save_report: Whether to save analysis report
            
        Returns:
            Dictionary with analysis results
        """
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'simulation_config': result.config.to_dict(),
            'summary_stats': result.to_dict(),
            'analysis': {}
        }
        
        # Win/Loss/Push distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        
        outcomes = ['Wins', 'Losses', 'Pushes']
        counts = [result.wins, result.losses, result.pushes]
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        
        bars = ax.bar(outcomes, counts, color=colors)
        ax.set_ylabel('Count')
        ax.set_xlabel('Outcome')
        ax.set_title(f'Game Outcomes (Total: {result.total_hands:,})')
        
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height, 
                    f'{count:,}\n({count/result.total_hands*100:.1f}%)',
                    ha='center', va='bottom')
        
        chart_path = self.output_dir / 'outcomes_distribution.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Action distribution
        if result.action_counts:
            fig, ax = plt.subplots(figsize=(10, 5))
            
            actions = list(result.action_counts.keys())
            action_counts = list(result.action_counts.values())
            
            ax.bar(actions, action_counts, color='steelblue')
            ax.set_ylabel('Count')
            ax.set_xlabel('Action')
            ax.set_title('Action Distribution')
            
            chart_path = self.output_dir / 'action_distribution.png'
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        # Performance summary
        analysis['analysis']['performance'] = {
            'win_rate': result.win_rate,
            'loss_rate': result.loss_rate,
            'push_rate': result.push_rate,
            'roi': result.roi,
            'net_gain': result.net_gain,
            'hands_per_second': result.hands_per_second,
            'theoretical_edge': -0.5,  # Basic strategy edge
            'edge_comparison': result.roi - (-0.5)
        }
        
        # Save analysis
        if save_report:
            self.storage.save_analysis_results(analysis, 'simulation_analysis')
        
        return analysis
    
    def analyze_model_predictions(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        class_names: List[str] = None,
        save_report: bool = True
    ) -> Dict:
        """
        Analyze model predictions vs true labels.
        
        Args:
            predictions: Model predictions
            labels: True labels
            class_names: List of class names
            save_report: Whether to save report
            
        Returns:
            Dictionary with analysis results
        """
        if class_names is None:
            class_names = ['Hit', 'Stand', 'Double', 'Split']
        
        from sklearn.metrics import confusion_matrix, classification_report
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'accuracy': np.mean(predictions == labels),
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'classification_report': classification_report(
                labels, predictions, target_names=class_names, output_dict=True
            )
        }
        
        # Confusion matrix visualization
        fig, ax = plt.subplots(figsize=(10, 8))
        
        cm = np.array(analysis['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        
        chart_path = self.output_dir / 'confusion_matrix.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Per-class accuracy
        per_class_acc = {}
        for i, class_name in enumerate(class_names):
            mask = labels == i
            correct = np.sum(predictions[mask] == i)
            total = np.sum(mask)
            per_class_acc[class_name] = correct / total if total > 0 else 0
        
        analysis['per_class_accuracy'] = per_class_acc
        
        # Save analysis
        if save_report:
            self.storage.save_analysis_results(analysis, 'model_evaluation')
        
        return analysis
    
    def compare_strategies(
        self,
        strategy_results: Dict[str, SimulationResult],
        save_report: bool = True
    ) -> Dict:
        """
        Compare multiple strategies.
        
        Args:
            strategy_results: Dictionary of strategy name -> SimulationResult
            save_report: Whether to save report
            
        Returns:
            Dictionary with comparison analysis
        """
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'strategies': list(strategy_results.keys()),
            'comparison': {}
        }
        
        # Compare win rates
        fig, ax = plt.subplots(figsize=(12, 5))
        
        strategies = list(strategy_results.keys())
        win_rates = [strategy_results[s].win_rate * 100 for s in strategies]
        
        x = range(len(strategies))
        bars = ax.bar(x, win_rates, color='forestgreen', alpha=0.7)
        
        ax.set_xlabel('Strategy')
        ax.set_ylabel('Win Rate (%)')
        ax.set_title('Win Rate Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=45)
        
        chart_path = self.output_dir / 'strategy_win_rates.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Compare ROI
        fig, ax = plt.subplots(figsize=(12, 5))
        
        rois = [strategy_results[s].roi for s in strategies]
        
        colors = ['green' if r > 0 else 'red' for r in rois]
        bars = ax.bar(x, rois, color=colors, alpha=0.7)
        
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax.set_xlabel('Strategy')
        ax.set_ylabel('ROI (%)')
        ax.set_title('ROI Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=45)
        
        chart_path = self.output_dir / 'strategy_roi.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Summary table
        summary_data = []
        for name, res in strategy_results.items():
            summary_data.append({
                'Strategy': name,
                'Hands': res.total_hands,
                'Win Rate (%)': f"{res.win_rate*100:.2f}",
                'ROI (%)': f"{res.roi:.2f}",
                'Net Gain': f"${res.net_gain:.2f}",
                'Hands/sec': f"{res.hands_per_second:.1f}"
            })
        
        analysis['comparison']['summary_table'] = summary_data
        
        # Save analysis
        if save_report:
            self.storage.save_analysis_results(analysis, 'strategy_comparison')
        
        return analysis
    
    def generate_report(
        self,
        simulation_result: SimulationResult,
        model_accuracy: Optional[float] = None,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate a comprehensive analysis report.
        
        Args:
            simulation_result: Simulation results
            model_accuracy: Model classification accuracy
            output_path: Path to save report
            
        Returns:
            Path to generated report
        """
        if output_path is None:
            output_path = str(self.output_dir / 'analysis_report.md')
        
        report = f"""# Blackjack Strategy Bot Analysis Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Executive Summary

This report presents the analysis of a Blackjack strategy bot trained using supervised machine learning.

The neural network was trained on basic strategy data and evaluated through Monte Carlo simulation.

"""
        
        # Add simulation results
        report += f"""
## Simulation Results

- **Total Hands Played**: {simulation_result.total_hands:,}
- **Win Rate**: {simulation_result.win_rate*100:.2f}%
- **Loss Rate**: {simulation_result.loss_rate*100:.2f}%
- **Push Rate**: {simulation_result.push_rate*100:.2f}%
- **Return on Investment (ROI)**: {simulation_result.roi:.2f}%
- **Net Gain/Loss**: ${simulation_result.net_gain:.2f}
- **Execution Time**: {simulation_result.execution_time:.2f} seconds
- **Hands per Second**: {simulation_result.hands_per_second:.1f}

### Action Distribution
"""
        
        for action, count in simulation_result.action_counts.items():
            report += f"- **{action.title()}**: {count:,} ({count/simulation_result.total_hands*100:.1f}%)\n"
        
        if model_accuracy is not None:
            report += f"""
## Model Performance
- **Classification Accuracy**: {model_accuracy*100:.2f}%
- **Theoretical House Edge**: ~0.5%
- **Model vs Theoretical**: {simulation_result.roi - (-0.5):.2f} percentage points difference
"""
        
        report += """
## Configuration
"""
        
        config = simulation_result.config
        report += f"""- **Number of Decks**: {config.num_decks}
- **Blackjack Pays**: {config.blackjack_pays}:1
- **Dealer Hits Soft 17**: {config.dealer_hits_soft_17}
- **Bet Size**: {config.bet}
"""
        
        report += """
## Conclusion
The model demonstrates the ability to learn and apply Blackjack basic strategy.
Performance metrics indicate how well the model generalizes from training data.
"""
        
        # Save report
        with open(output_path, 'w') as f:
            f.write(report)
        
        return output_path