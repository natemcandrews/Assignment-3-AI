#!/usr/bin/env python
"""
Main entry point for Blackjack Strategy Bot.
Provides CLI interface for training, simulation, and analysis.
"""
import argparse
import sys
from pathlib import Path

from .game import BlackjackEngine, Action
from .strategy import BasicStrategy, create_basic_strategy_function
from .data import DataStorage, BlackjackDatasetGenerator
from .model import BlackjackStrategyModel
from .simulation import MonteCarloSimulator, SimulationConfig, SimulationResult
from .analysis import BlackjackAnalyzer


def cmd_train(args):
    """Train the neural network model."""
    print("=" * 60)
    print("Training Blackjack Strategy Model")
    print("=" * 60)
    
    # Initialize storage
    storage = DataStorage(args.data_dir)
    
    # Generate dataset
    print(f"\nGenerating dataset with {args.samples} samples...")
    generator = BlackjackDatasetGenerator(seed=args.seed)
    df = generator.generate_augmented_dataset(
        num_samples=args.samples,
        include_noise=args.noise,
        noise_ratio=args.noise_ratio
    )
    
    print(f"Dataset size: {len(df)} samples")
    
    # Save initial states
    states = BasicStrategy.get_all_states()
    storage.save_initial_states(states, format='csv')
    print(f"Saved {len(states)} initial states to {args.data_dir}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = generator.create_dataloaders(
        df,
        batch_size=args.batch_size,
        test_size=args.test_split,
        val_size=args.val_split
    )
    
    # Initialize model
    model = BlackjackStrategyModel(
        hidden_sizes=args.hidden_sizes,
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate
    )
    
    print(f"\nModel architecture: {args.hidden_sizes}")
    print(f"Training for {args.epochs} epochs...\n")
    
    # Train
    model.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        verbose=True
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics = model.evaluate(test_loader)
    print(f"Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    
    # Save model
    model_path = Path(args.data_dir) / "model_checkpoints" / f"model_{args.samples}_samples.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    print(f"\nModel saved to: {model_path}")
    
    # Save training results
    storage.save_model_checkpoint(
        model_state=model.model.state_dict(),
        hyperparameters=model.get_hyperparameters(),
        metrics=model.get_metrics()
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


def cmd_simulate(args):
    """Run Monte Carlo simulation."""
    print("=" * 60)
    print("Running Monte Carlo Simulation")
    print("=" * 60)
    
    # Initialize storage
    storage = DataStorage(args.data_dir)
    
    # Create simulator config
    config = SimulationConfig(
        num_hands=args.num_hands,
        num_sessions=args.sessions,
        bet=args.bet,
        num_decks=args.decks,
        blackjack_pays=1.5 if args.blackjack_pays == "3:2" else 1.2,
        dealer_hits_soft_17=args.hit_soft_17,
        seed=args.seed
    )
    
    # Create simulator
    simulator = MonteCarloSimulator(config)
    
    # Determine strategy to use
    if args.model_path:
        print(f"\nLoading model from: {args.model_path}")
        model = BlackjackStrategyModel()
        model.load(args.model_path)
        strategy = model.create_strategy_function()
        strategy_name = "ML Model"
    else:
        print("\nUsing basic strategy")
        strategy = create_basic_strategy_function()
        strategy_name = "Basic Strategy"
    
    # Run simulation
    print(f"\nSimulating {args.num_hands} hands with {strategy_name}...")
    print(f"Configuration: {args.decks} decks, blackjack pays {args.blackjack_pays}")
    
    result = simulator.run(
        strategy=strategy,
        record_rounds=args.record_rounds,
        progress_bar=not args.quiet
    )
    
    # Print results
    print("\n" + "-" * 40)
    print("SIMULATION RESULTS")
    print("-" * 40)
    print(f"Total Hands:    {result.total_hands:,}")
    print(f"Wins:           {result.wins:,} ({result.win_rate*100:.2f}%)")
    print(f"Losses:         {result.losses:,} ({result.loss_rate*100:.2f}%)")
    print(f"Pushes:         {result.pushes:,} ({result.push_rate*100:.2f}%)")
    print(f"Blackjacks:     {result.blackjacks:,}")
    print(f"Busts:          {result.busts:,}")
    print(f"Net Gain:       ${result.net_gain:,.2f}")
    print(f"ROI:            {result.roi:.2f}%")
    print(f"Execution Time: {result.execution_time:.2f}s ({result.hands_per_second:.0f} hands/sec)")
    print("-" * 40)
    
    # Save results
    if args.save_results:
        session_id = f"sim_{args.num_hands}_hands"
        storage.save_simulation_results(
            result.to_dict(),
            rounds_data=None,
            session_id=session_id
        )
        print(f"\nResults saved to {args.data_dir}")
    
    # Generate analysis if requested
    if args.analyze:
        analyzer = BlackjackAnalyzer(args.output_dir)
        analyzer.analyze_simulation_results(result)
        print(f"Analysis saved to {args.output_dir}")


def cmd_analyze(args):
    """Analyze existing results."""
    print("=" * 60)
    print("Analyzing Results")
    print("=" * 60)
    
    storage = DataStorage(args.data_dir)
    analyzer = BlackjackAnalyzer(args.output_dir)
    
    # Load simulation results
    sessions = storage.list_simulation_sessions()
    
    if not sessions:
        print("No simulation sessions found. Run a simulation first.")
        return
    
    print(f"\nFound {len(sessions)} simulation sessions")
    
    # Analyze most recent session
    latest = sessions[-1]
    print(f"Analyzing session: {latest}")
    
    summary, rounds = storage.load_simulation_results(latest)
    
    # Create SimulationResult from summary
    from .simulation import SimulationConfig, SimulationResult
    config = SimulationConfig(
        num_hands=summary['hands_played'],
        num_sessions=1
    )
    result = SimulationResult(config=config)
    result.total_hands = summary['hands_played']
    result.wins = summary['wins']
    result.losses = summary['losses']
    result.pushes = summary['pushes']
    result.blackjacks = summary.get('blackjacks', 0)
    result.busts = summary.get('busts', 0)
    result.total_bet = summary['total_bet']
    result.total_payout = summary['total_payout']
    result.action_counts = summary.get('action_counts', {})
    
    analysis = analyzer.analyze_simulation_results(result)
    
    # Generate report
    report_path = analyzer.generate_report(result)
    print(f"\nReport generated: {report_path}")


def cmd_generate_data(args):
    """Generate and save training data."""
    print("=" * 60)
    print("Generating Training Data")
    print("=" * 60)
    
    storage = DataStorage(args.data_dir)
    generator = BlackjackDatasetGenerator(seed=args.seed)
    
    # Generate basic strategy dataset
    print("\nGenerating basic strategy states...")
    basic_df = generator.generate_basic_strategy_dataset()
    print(f"Basic strategy states: {len(basic_df)}")
    
    # Generate augmented dataset
    print(f"\nGenerating augmented dataset with {args.samples} samples...")
    augmented_df = generator.generate_augmented_dataset(
        num_samples=args.samples,
        include_noise=args.noise,
        noise_ratio=args.noise_ratio
    )
    print(f"Total dataset size: {len(augmented_df)}")
    
    # Save datasets
    basic_path = storage.save_initial_states(basic_df.to_dict('records'), format=args.format)
    print(f"\nBasic strategy saved to: {basic_path}")
    
    # Save augmented dataset
    augmented_path = Path(args.data_dir) / "initial_states" / f"augmented_dataset_{args.samples}.{args.format}"
    if args.format == 'csv':
        augmented_df.to_csv(augmented_path, index=False)
    elif args.format == 'parquet':
        augmented_df.to_parquet(augmented_path, index=False)
    elif args.format == 'json':
        augmented_df.to_json(augmented_path, orient='records', indent=2)
    print(f"Augmented dataset saved to: {augmented_path}")
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"  Action distribution:")
    for action in augmented_df['optimal_action'].unique():
        count = (augmented_df['optimal_action'] == action).sum()
        print(f"    {action}: {count} ({count/len(augmented_df)*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Blackjack Strategy Bot - Train, Simulate, and Analyze",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the neural network model')
    train_parser.add_argument('--samples', type=int, default=10000,
                          help='Number of training samples')
    train_parser.add_argument('--epochs', type=int, default=100,
                          help='Number of training epochs')
    train_parser.add_argument('--batch-size', type=int, default=64,
                          help='Batch size for training')
    train_parser.add_argument('--hidden-sizes', type=int, nargs='+', default=[128, 64, 32],
                          help='Hidden layer sizes')
    train_parser.add_argument('--dropout', type=float, default=0.2,
                          help='Dropout rate')
    train_parser.add_argument('--learning-rate', type=float, default=0.001,
                          help='Learning rate')
    train_parser.add_argument('--patience', type=int, default=10,
                          help='Early stopping patience')
    train_parser.add_argument('--test-split', type=float, default=0.2,
                          help='Test set fraction')
    train_parser.add_argument('--val-split', type=float, default=0.1,
                          help='Validation set fraction')
    train_parser.add_argument('--noise', action='store_true',
                          help='Add label noise to training data')
    train_parser.add_argument('--noise-ratio', type=float, default=0.05,
                          help='Ratio of labels to flip')
    train_parser.add_argument('--seed', type=int, default=42,
                          help='Random seed')
    train_parser.add_argument('--data-dir', type=str, default='data',
                          help='Directory for data storage')
    
    # Simulate command
    sim_parser = subparsers.add_parser('simulate', help='Run Monte Carlo simulation')
    sim_parser.add_argument('--num-hands', type=int, default=10000,
                            help='Number of hands to simulate')
    sim_parser.add_argument('--sessions', type=int, default=1,
                          help='Number of simulation sessions')
    sim_parser.add_argument('--bet', type=float, default=1.0,
                       help='Bet per hand')
    sim_parser.add_argument('--decks', type=int, default=6,
                        help='Number of decks')
    sim_parser.add_argument('--blackjack-pays', type=str, default='3:2', choices=['3:2', '6:5'],
                            help='Blackjack payout ratio')
    sim_parser.add_argument('--hit-soft-17', action='store_true',
                               help='Dealer hits on soft 17')
    sim_parser.add_argument('--model-path', type=str,
                          help='Path to trained model')
    sim_parser.add_argument('--save-results', action='store_true',
                            help='Save simulation results')
    sim_parser.add_argument('--record-rounds', action='store_true',
                               help='Record individual round data')
    sim_parser.add_argument('--analyze', action='store_true',
                          help='Generate analysis after simulation')
    sim_parser.add_argument('--quiet', action='store_true',
                         help='Suppress progress bar')
    sim_parser.add_argument('--seed', type=int,
                          help='Random seed')
    sim_parser.add_argument('--data-dir', type=str, default='data',
                          help='Directory for data storage')
    sim_parser.add_argument('--output-dir', type=str, default='analysis_output',
                            help='Directory for analysis output')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze simulation results')
    analyze_parser.add_argument('--data-dir', type=str, default='data',
                              help='Directory containing simulation data')
    analyze_parser.add_argument('--output-dir', type=str, default='analysis_output',
                              help='Directory for analysis output')
    
    # Generate data command
    gen_parser = subparsers.add_parser('generate', help='Generate training data')
    gen_parser.add_argument('--samples', type=int, default=10000,
                          help='Number of samples to generate')
    gen_parser.add_argument('--noise', action='store_true',
                         help='Add label noise')
    gen_parser.add_argument('--noise-ratio', type=float, default=0.05,
                            help='Ratio of labels to flip')
    gen_parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    gen_parser.add_argument('--data-dir', type=str, default='data',
                          help='Directory for data storage')
    gen_parser.add_argument('--format', type=str, default='csv', choices=['csv', 'parquet', 'json'],
                          help='Output format')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'simulate':
        cmd_simulate(args)
    elif args.command == 'analyze':
        cmd_analyze(args)
    elif args.command == 'generate':
        cmd_generate_data(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()