import unittest
import pandas as pd
import numpy as np
import sys
import os

from src.data_collector import NBADataCollector

class TestNBADataCollector(unittest.TestCase):
    
    def setUp(self):
        self.collector = NBADataCollector()
    
    def test_generate_sample_games(self):
        games = self.collector._generate_sample_games(n_games=50)
        
        self.assertIsInstance(games, pd.DataFrame)
        self.assertEqual(len(games), 50)
        
        expected_columns = [
            'GAME_DATE', 'GAME_ID', 'TEAM_ID_HOME', 'TEAM_NAME_HOME',
            'TEAM_ID_AWAY', 'TEAM_NAME_AWAY', 'PTS_HOME', 'PTS_AWAY',
            'HOME_WIN'
        ]
        
        for col in expected_columns:
            self.assertIn(col, games.columns)
    
    def test_generate_sample_player_stats(self):
        players = self.collector._generate_sample_player_stats()
        
        self.assertIsInstance(players, pd.DataFrame)
        self.assertGreater(len(players), 0)
        
        expected_columns = [
            'PLAYER_NAME', 'TEAM', 'AGE', 'GP', 'MIN',
            'PTS', 'REB', 'AST', 'STL', 'BLK',
            'FG_PCT', 'FG3_PCT', 'FT_PCT', 'TS_PCT'
        ]
        
        for col in expected_columns:
            self.assertIn(col, players.columns)
    
    def test_generate_sample_shot_data(self):
        shots = self.collector._generate_sample_shot_data(n_shots=100)
        
        self.assertIsInstance(shots, pd.DataFrame)
        self.assertEqual(len(shots), 100)
        
        expected_columns = [
            'player', 'x', 'y', 'shot_type', 'made'
        ]
        
        for col in expected_columns:
            self.assertIn(col, shots.columns)
        
        # Check data types
        self.assertIsInstance(shots['x'].iloc[0], float)
        self.assertIsInstance(shots['y'].iloc[0], float)
        self.assertIn(shots['shot_type'].iloc[0], ['3PT', '2PT', 'Paint'])
        self.assertIn(shots['made'].iloc[0], [0, 1])
    
    def test_generate_sample_team_stats(self):
        teams = self.collector._generate_sample_team_stats()
        
        self.assertIsInstance(teams, pd.DataFrame)
        self.assertGreater(len(teams), 20)  # Should have all 30 teams
        
        expected_columns = [
            'TEAM_ID', 'TEAM_NAME', 'W', 'L', 'PCT',
            'OFF_RATING', 'DEF_RATING', 'NET_RATING'
        ]
        
        for col in expected_columns:
            self.assertIn(col, teams.columns)

if __name__ == '__main__':
    unittest.main()