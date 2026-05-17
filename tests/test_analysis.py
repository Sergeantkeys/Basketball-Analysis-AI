import unittest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from game_analyzer import GameAnalyzer
from win_predictor import WinPredictor
from shot_selection import ShotAnalyzer
from lineup_optimizer import LineupOptimizer
from player_efficiency import PlayerEfficiency

class TestGameAnalyzer(unittest.TestCase):
    
    def setUp(self):
        self.analyzer = GameAnalyzer()
        self.sample_game_data = pd.DataFrame({
            'PTS_HOME': [110, 105, 115],
            'PTS_AWAY': [108, 102, 112],
            'FG_PCT_HOME': [0.48, 0.46, 0.50],
            'FG_PCT_AWAY': [0.47, 0.45, 0.49],
            'FG3_PCT_HOME': [0.36, 0.34, 0.38],
            'FG3_PCT_AWAY': [0.35, 0.33, 0.37],
            'REB_HOME': [45, 42, 48],
            'REB_AWAY': [43, 41, 47],
            'AST_HOME': [25, 23, 27],
            'AST_AWAY': [24, 22, 26],
            'TOV_HOME': [12, 14, 11],
            'TOV_AWAY': [13, 15, 12],
            'HOME_WIN': [1, 1, 1]
        })
    
    def test_calculate_basic_stats(self):
        stats = self.analyzer._calculate_basic_stats(self.sample_game_data)
        
        self.assertIn('home_points', stats)
        self.assertIn('away_points', stats)
        self.assertIn('point_differential', stats)
        self.assertIsInstance(stats['home_points'], float)
        self.assertIsInstance(stats['away_points'], float)
    
    def test_calculate_four_factors(self):
        factors = self.analyzer._calculate_four_factors(self.sample_game_data)
        
        self.assertIn('home', factors)
        self.assertIn('away', factors)
        self.assertIn('efg', factors['home'])
        self.assertIn('tov_rate', factors['home'])
        self.assertIn('orb_rate', factors['home'])
        self.assertIn('ft_rate', factors['home'])
    
    def test_generate_insights(self):
        analysis = self.analyzer.analyze_game(self.sample_game_data)
        
        self.assertIn('insights', analysis)
        self.assertIsInstance(analysis['insights'], list)
        self.assertGreater(len(analysis['insights']), 0)

class TestWinPredictor(unittest.TestCase):
    
    def setUp(self):
        self.predictor = WinPredictor()
        self.sample_training_data = pd.DataFrame({
            'home_efg': np.random.uniform(0.50, 0.58, 100),
            'away_efg': np.random.uniform(0.50, 0.58, 100),
            'home_tov_rate': np.random.uniform(12, 16, 100),
            'away_tov_rate': np.random.uniform(12, 16, 100),
            'home_reb_rate': np.random.uniform(48, 52, 100),
            'away_reb_rate': np.random.uniform(48, 52, 100),
            'home_ft_rate': np.random.uniform(0.18, 0.25, 100),
            'away_ft_rate': np.random.uniform(0.18, 0.25, 100),
            'home_rest_days': np.random.randint(0, 5, 100),
            'away_rest_days': np.random.randint(0, 5, 100),
            'home_last5_wins': np.random.randint(0, 6, 100),
            'away_last5_wins': np.random.randint(0, 6, 100),
            'HOME_WIN': np.random.choice([0, 1], 100, p=[0.4, 0.6])
        })
    
    def test_prepare_features(self):
        X, y = self.predictor.prepare_features(self.sample_training_data)
        
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertEqual(X.shape[0], len(self.sample_training_data))
        self.assertEqual(y.shape[0], len(self.sample_training_data))
    
    def test_predict_proba(self):
        # Train the model first
        results = self.predictor.train(self.sample_training_data)
        
        # Create test features
        test_features = np.array([
            [0.55, 0.53, 14.0, 15.0, 50.0, 49.0, 0.22, 0.20, 2, 1, 4, 3]
        ])
        
        proba = self.predictor.predict_proba(test_features)
        
        self.assertIsInstance(proba, np.ndarray)
        self.assertEqual(proba.shape[1], 2)  # Two classes
        self.assertTrue(np.all(proba >= 0))
        self.assertTrue(np.all(proba <= 1))
        self.assertTrue(np.allclose(proba.sum(axis=1), 1))

class TestShotAnalyzer(unittest.TestCase):
    
    def setUp(self):
        self.analyzer = ShotAnalyzer(n_clusters=4)
        np.random.seed(42)
        
        self.sample_shot_data = pd.DataFrame({
            'x': np.random.uniform(-250, 250, 200),
            'y': np.random.uniform(0, 400, 200),
            'made': np.random.binomial(1, 0.45, 200),
            'player': np.random.choice(['Player A', 'Player B', 'Player C'], 200),
            'shot_type': np.random.choice(['3PT', '2PT', 'Paint'], 200, p=[0.4, 0.4, 0.2])
        })
    
    def test_analyze_shots(self):
        analysis = self.analyzer.analyze_shots(self.sample_shot_data)
        
        self.assertIn('basic_stats', analysis)
        self.assertIn('clusters', analysis)
        self.assertIn('zone_efficiency', analysis)
        self.assertIn('recommendations', analysis)
        
        self.assertIsInstance(analysis['basic_stats'], dict)
        self.assertIsInstance(analysis['clusters'], dict)
        self.assertIsInstance(analysis['zone_efficiency'], pd.DataFrame)
        self.assertIsInstance(analysis['recommendations'], list)
    
    def test_cluster_shots(self):
        clusters = self.analyzer._cluster_shots(self.sample_shot_data)
        
        self.assertIsInstance(clusters, dict)
        self.assertEqual(len(clusters), 4)  # n_clusters
        self.assertIn(0, clusters)
        self.assertIn('center_x', clusters[0])
        self.assertIn('center_y', clusters[0])
        self.assertIn('fg_percentage', clusters[0])

class TestLineupOptimizer(unittest.TestCase):
    
    def setUp(self):
        self.optimizer = LineupOptimizer()
        
        # Create sample player data
        player_data = pd.DataFrame({
            'PLAYER_NAME': [
                'Player A', 'Player B', 'Player C', 
                'Player D', 'Player E', 'Player F',
                'Player G', 'Player H', 'Player I', 'Player J'
            ],
            'MIN': [35.0] * 10,
            'OFF_RATING': [115.0, 118.0, 112.0, 120.0, 116.0, 
                          113.0, 119.0, 117.0, 114.0, 121.0],
            'DEF_RATING': [110.0, 112.0, 108.0, 115.0, 111.0,
                          109.0, 113.0, 110.0, 112.0, 114.0],
            'USG_PCT': [0.25, 0.28, 0.22, 0.30, 0.26,
                       0.24, 0.29, 0.27, 0.23, 0.31],
            'TS_PCT': [0.58, 0.60, 0.56, 0.62, 0.59,
                      0.57, 0.61, 0.59, 0.58, 0.63],
            'AST_PCT': [0.20, 0.25, 0.18, 0.28, 0.22,
                       0.19, 0.27, 0.24, 0.21, 0.30],
            'REB_PCT': [0.12, 0.15, 0.10, 0.18, 0.13,
                       0.11, 0.17, 0.14, 0.12, 0.19]
        })
        
        self.optimizer.load_players(player_data)
    
    def test_optimize_lineups(self):
        player_names = ['Player A', 'Player B', 'Player C', 'Player D', 
                       'Player E', 'Player F', 'Player G', 'Player H']
        
        lineups = self.optimizer.optimize_lineups(
            player_names=player_names,
            n_lineups=3,
            target_metric='net_rating',
            max_minutes=36,
            time_limit=2
        )
        
        self.assertIsInstance(lineups, list)
        self.assertLessEqual(len(lineups), 3)
        
        if len(lineups) > 0:
            lineup = lineups[0]
            self.assertIsInstance(lineup.players, list)
            self.assertEqual(len(lineup.players), 5)
            self.assertIsInstance(lineup.net_rating, float)
            self.assertIsInstance(lineup.synergy_score, float)

class TestPlayerEfficiency(unittest.TestCase):
    
    def setUp(self):
        self.efficiency = PlayerEfficiency()
        
        self.sample_player = pd.Series({
            'PLAYER': 'Test Player',
            'TEAM': 'TEST',
            'POSITION': 'SF',
            'AGE': 27,
            'GP': 60,
            'MIN': 32.0,
            'PTS': 20.0,
            'FGM': 7.5,
            'FGA': 15.0,
            'FTM': 3.5,
            'FTA': 4.5,
            'REB': 6.0,
            'AST': 4.0,
            'STL': 1.2,
            'BLK': 0.8,
            'TOV': 2.5,
            'PF': 2.0,
            'OFF_RATING': 115.0,
            'DEF_RATING': 110.0
        })
    
    def test_calculate_per(self):
        per = self.efficiency.calculate_per(self.sample_player)
        
        self.assertIsInstance(per, float)
        self.assertGreater(per, 0)
        self.assertLess(per, 40)
    
    def test_create_player_profile(self):
        profile = self.efficiency.create_player_profile(self.sample_player)
        
        self.assertIsInstance(profile, dict)
        self.assertIn('basic_info', profile)
        self.assertIn('scoring', profile)
        self.assertIn('playmaking', profile)
        self.assertIn('rebounding', profile)
        self.assertIn('defense', profile)
        self.assertIn('advanced_metrics', profile)
        self.assertIn('playstyle', profile)
        
        self.assertEqual(profile['basic_info']['name'], 'Test Player')
        self.assertIn('per', profile['advanced_metrics'])
    
    def test_calculate_composite_score(self):
        score = self.efficiency.calculate_composite_score(self.sample_player)
        
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)

if __name__ == '__main__':
    unittest.main()