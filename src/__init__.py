"""
Basketball Analysis AI - Advanced NBA Analytics Platform
"""

__version__ = '2.0.0'
__author__ = 'Basketball Analysis AI Team'
__description__ = 'Advanced NBA analytics with machine learning predictions'

from .data_collector import NBADataCollector
from .game_analyzer import GameAnalyzer
from .win_predictor import WinPredictor
from .shot_selection import ShotAnalyzer
from .lineup_optimizer import LineupOptimizer
from .player_efficiency import PlayerEfficiency
from .defensive_strategy import DefenseAnalyzer
from .utils import DataLoader, FeatureEngineer
from .visualization import CourtVisualizer, create_radar_chart

__all__ = [
    'NBADataCollector',
    'GameAnalyzer',
    'WinPredictor',
    'ShotAnalyzer',
    'LineupOptimizer',
    'PlayerEfficiency',
    'DefenseAnalyzer',
    'DataLoader',
    'FeatureEngineer',
    'CourtVisualizer',
    'create_radar_chart'
]