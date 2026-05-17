import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import pickle
import json
from datetime import datetime, timedelta
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

class DataLoader:
    """Utility class for loading and saving data"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def load_data(self, filename: str, file_type: str = 'csv') -> pd.DataFrame:
        """Load data from file"""
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            logger.warning(f"File {filepath} not found. Creating sample data.")
            return self._create_sample_data(filename)
        
        try:
            if file_type == 'csv':
                return pd.read_csv(filepath)
            elif file_type == 'json':
                return pd.read_json(filepath)
            elif file_type == 'pkl':
                return pd.read_pickle(filepath)
            elif file_type == 'parquet':
                return pd.read_parquet(filepath)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return pd.DataFrame()
    
    def save_data(self, data: pd.DataFrame, filename: str, file_type: str = 'csv'):
        """Save data to file"""
        filepath = self.data_dir / filename
        
        try:
            if file_type == 'csv':
                data.to_csv(filepath, index=False)
            elif file_type == 'json':
                data.to_json(filepath, orient='records')
            elif file_type == 'pkl':
                data.to_pickle(filepath)
            elif file_type == 'parquet':
                data.to_parquet(filepath)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            logger.info(f"Data saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving to {filepath}: {e}")
    
    def _create_sample_data(self, filename: str) -> pd.DataFrame:
        """Create sample data for demonstration"""
        if 'games' in filename.lower():
            return self._create_sample_games()
        elif 'players' in filename.lower():
            return self._create_sample_players()
        elif 'shots' in filename.lower():
            return self._create_sample_shots()
        elif 'teams' in filename.lower():
            return self._create_sample_teams()
        else:
            return pd.DataFrame()
    
    def _create_sample_games(self) -> pd.DataFrame:
        """Create sample game data"""
        np.random.seed(42)
        n_games = 500
        
        teams = ['LAL', 'GSW', 'BOS', 'MIL', 'DEN', 'PHX', 'MIA', 'PHI']
        dates = pd.date_range(start='2023-10-01', periods=n_games, freq='D')
        
        games = []
        for i in range(n_games):
            home = np.random.choice(teams)
            away = np.random.choice([t for t in teams if t != home])
            
            home_pts = np.random.randint(95, 125)
            away_pts = np.random.randint(95, 125)
            
            game = {
                'GAME_ID': f'002{i:06d}',
                'GAME_DATE': dates[i].strftime('%Y-%m-%d'),
                'HOME_TEAM': home,
                'AWAY_TEAM': away,
                'HOME_PTS': home_pts,
                'AWAY_PTS': away_pts,
                'HOME_WIN': 1 if home_pts > away_pts else 0,
                'HOME_FG_PCT': np.random.uniform(0.45, 0.55),
                'AWAY_FG_PCT': np.random.uniform(0.45, 0.55),
                'HOME_3P_PCT': np.random.uniform(0.34, 0.42),
                'AWAY_3P_PCT': np.random.uniform(0.34, 0.42),
                'HOME_REB': np.random.randint(40, 55),
                'AWAY_REB': np.random.randint(40, 55),
                'HOME_AST': np.random.randint(20, 32),
                'AWAY_AST': np.random.randint(20, 32),
                'HOME_TOV': np.random.randint(10, 18),
                'AWAY_TOV': np.random.randint(10, 18)
            }
            games.append(game)
        
        return pd.DataFrame(games)
    
    def _create_sample_players(self) -> pd.DataFrame:
        """Create sample player data"""
        players = [
            {'PLAYER': 'LeBron James', 'TEAM': 'LAL', 'POS': 'SF', 'AGE': 38,
             'GP': 55, 'MIN': 35.2, 'PTS': 28.9, 'REB': 8.3, 'AST': 6.8,
             'STL': 1.5, 'BLK': 0.9, 'FG_PCT': 0.512, 'FG3_PCT': 0.321,
             'FT_PCT': 0.761, 'TS_PCT': 0.612, 'USG_PCT': 0.31},
            {'PLAYER': 'Stephen Curry', 'TEAM': 'GSW', 'POS': 'PG', 'AGE': 35,
             'GP': 56, 'MIN': 34.7, 'PTS': 29.4, 'REB': 6.1, 'AST': 6.3,
             'STL': 0.9, 'BLK': 0.4, 'FG_PCT': 0.492, 'FG3_PCT': 0.427,
             'FT_PCT': 0.915, 'TS_PCT': 0.653, 'USG_PCT': 0.33},
            {'PLAYER': 'Giannis Antetokounmpo', 'TEAM': 'MIL', 'POS': 'PF', 'AGE': 28,
             'GP': 63, 'MIN': 32.6, 'PTS': 31.1, 'REB': 11.8, 'AST': 5.7,
             'STL': 0.8, 'BLK': 0.8, 'FG_PCT': 0.553, 'FG3_PCT': 0.275,
             'FT_PCT': 0.645, 'TS_PCT': 0.638, 'USG_PCT': 0.37},
            {'PLAYER': 'Nikola Jokic', 'TEAM': 'DEN', 'POS': 'C', 'AGE': 28,
             'GP': 69, 'MIN': 33.7, 'PTS': 24.5, 'REB': 11.8, 'AST': 9.8,
             'STL': 1.3, 'BLK': 0.7, 'FG_PCT': 0.632, 'FG3_PCT': 0.383,
             'FT_PCT': 0.821, 'TS_PCT': 0.701, 'USG_PCT': 0.29},
            {'PLAYER': 'Luka Doncic', 'TEAM': 'DAL', 'POS': 'PG', 'AGE': 24,
             'GP': 66, 'MIN': 36.3, 'PTS': 32.4, 'REB': 8.6, 'AST': 8.0,
             'STL': 1.4, 'BLK': 0.5, 'FG_PCT': 0.496, 'FG3_PCT': 0.341,
             'FT_PCT': 0.743, 'TS_PCT': 0.619, 'USG_PCT': 0.39},
            {'PLAYER': 'Jayson Tatum', 'TEAM': 'BOS', 'POS': 'SF', 'AGE': 25,
             'GP': 74, 'MIN': 36.9, 'PTS': 30.1, 'REB': 8.8, 'AST': 4.6,
             'STL': 1.1, 'BLK': 0.7, 'FG_PCT': 0.466, 'FG3_PCT': 0.350,
             'FT_PCT': 0.854, 'TS_PCT': 0.608, 'USG_PCT': 0.32},
            {'PLAYER': 'Kevin Durant', 'TEAM': 'PHX', 'POS': 'SF', 'AGE': 35,
             'GP': 47, 'MIN': 35.6, 'PTS': 29.1, 'REB': 6.7, 'AST': 5.0,
             'STL': 0.7, 'BLK': 1.4, 'FG_PCT': 0.556, 'FG3_PCT': 0.404,
             'FT_PCT': 0.916, 'TS_PCT': 0.672, 'USG_PCT': 0.31},
            {'PLAYER': 'Joel Embiid', 'TEAM': 'PHI', 'POS': 'C', 'AGE': 29,
             'GP': 34, 'MIN': 34.6, 'PTS': 33.1, 'REB': 10.2, 'AST': 4.2,
             'STL': 1.0, 'BLK': 1.7, 'FG_PCT': 0.548, 'FG3_PCT': 0.330,
             'FT_PCT': 0.857, 'TS_PCT': 0.658, 'USG_PCT': 0.38}
        ]
        
        return pd.DataFrame(players)
    
    def _create_sample_shots(self) -> pd.DataFrame:
        """Create sample shot data"""
        np.random.seed(42)
        n_shots = 1000
        
        players = ['LeBron James', 'Stephen Curry', 'Giannis Antetokounmpo',
                  'Kevin Durant', 'Jayson Tatum', 'Luka Doncic']
        
        shots = []
        for _ in range(n_shots):
            player = np.random.choice(players)
            
            # Generate shot location
            if np.random.random() < 0.4:  # 3PT
                x = np.random.uniform(-220, 220)
                y = np.random.uniform(140, 220)
                shot_type = '3PT'
                points = 3
            elif np.random.random() < 0.7:  # Paint
                x = np.random.uniform(-80, 80)
                y = np.random.uniform(0, 100)
                shot_type = 'Paint'
                points = 2
            else:  # Mid-range
                x = np.random.uniform(-150, 150)
                y = np.random.uniform(100, 140)
                shot_type = '2PT'
                points = 2
            
            # Shot success based on player and location
            if player == 'Stephen Curry' and shot_type == '3PT':
                made_prob = 0.45
            elif player == 'Giannis Antetokounmpo' and shot_type == 'Paint':
                made_prob = 0.75
            else:
                made_prob = 0.45
            
            made = np.random.binomial(1, made_prob)
            
            shots.append({
                'player': player,
                'x': x,
                'y': y,
                'shot_type': shot_type,
                'made': made,
                'points': points,
                'quarter': np.random.randint(1, 5),
                'game_clock': np.random.uniform(0, 2880)
            })
        
        return pd.DataFrame(shots)
    
    def _create_sample_teams(self) -> pd.DataFrame:
        """Create sample team data"""
        teams = [
            {'TEAM': 'LAL', 'W': 43, 'L': 39, 'PCT': 0.524, 
             'OFF_RTG': 115.2, 'DEF_RTG': 114.1, 'NET_RTG': 1.1,
             'PACE': 101.3, 'EFG_PCT': 0.543, 'TS_PCT': 0.578,
             'OREB_PCT': 0.252, 'DREB_PCT': 0.748, 'TOV_PCT': 0.138},
            {'TEAM': 'GSW', 'W': 44, 'L': 38, 'PCT': 0.537,
             'OFF_RTG': 116.8, 'DEF_RTG': 114.3, 'NET_RTG': 2.5,
             'PACE': 102.1, 'EFG_PCT': 0.558, 'TS_PCT': 0.593,
             'OREB_PCT': 0.238, 'DREB_PCT': 0.762, 'TOV_PCT': 0.142},
            {'TEAM': 'BOS', 'W': 57, 'L': 25, 'PCT': 0.695,
             'OFF_RTG': 118.4, 'DEF_RTG': 112.2, 'NET_RTG': 6.2,
             'PACE': 99.8, 'EFG_PCT': 0.567, 'TS_PCT': 0.602,
             'OREB_PCT': 0.262, 'DREB_PCT': 0.738, 'TOV_PCT': 0.132},
            {'TEAM': 'MIL', 'W': 58, 'L': 24, 'PCT': 0.707,
             'OFF_RTG': 117.1, 'DEF_RTG': 111.8, 'NET_RTG': 5.3,
             'PACE': 100.5, 'EFG_PCT': 0.561, 'TS_PCT': 0.597,
             'OREB_PCT': 0.271, 'DREB_PCT': 0.729, 'TOV_PCT': 0.135},
            {'TEAM': 'DEN', 'W': 53, 'L': 29, 'PCT': 0.646,
             'OFF_RTG': 118.9, 'DEF_RTG': 115.1, 'NET_RTG': 3.8,
             'PACE': 98.7, 'EFG_PCT': 0.572, 'TS_PCT': 0.608,
             'OREB_PCT': 0.283, 'DREB_PCT': 0.717, 'TOV_PCT': 0.128}
        ]
        
        return pd.DataFrame(teams)

class FeatureEngineer:
    """Feature engineering utilities"""
    
    def __init__(self):
        self.scaler = None
    
    def engineer_game_features(self, game_data: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from game data"""
        df = game_data.copy()
        
        # Basic features
        if 'HOME_PTS' in df.columns and 'AWAY_PTS' in df.columns:
            df['POINT_DIFF'] = df['HOME_PTS'] - df['AWAY_PTS']
            df['TOTAL_POINTS'] = df['HOME_PTS'] + df['AWAY_PTS']
        
        # Four Factors features
        if all(col in df.columns for col in ['HOME_FG_PCT', 'HOME_3P_PCT']):
            df['HOME_EFG'] = df['HOME_FG_PCT'] + 0.5 * df['HOME_3P_PCT']
        
        if all(col in df.columns for col in ['AWAY_FG_PCT', 'AWAY_3P_PCT']):
            df['AWAY_EFG'] = df['AWAY_FG_PCT'] + 0.5 * df['AWAY_3P_PCT']
        
        # Possession estimate
        if all(col in df.columns for col in ['HOME_FGA', 'HOME_FTA', 'HOME_TOV', 'HOME_REB', 'AWAY_REB']):
            df['HOME_POSS'] = 0.5 * ((df['HOME_FGA'] + 0.4 * df['HOME_FTA'] - 1.07 * 
                                     (df['HOME_REB'] / (df['HOME_REB'] + df['AWAY_REB'])) * 
                                     (df['HOME_FGA'] - df['HOME_FGM']) + df['HOME_TOV']) +
                                    (df['AWAY_FGA'] + 0.4 * df['AWAY_FTA'] - 1.07 * 
                                     (df['AWAY_REB'] / (df['HOME_REB'] + df['AWAY_REB'])) * 
                                     (df['AWAY_FGA'] - df['AWAY_FGM']) + df['AWAY_TOV']))
        
        # Efficiency metrics
        if 'HOME_PTS' in df.columns and 'HOME_POSS' in df.columns:
            df['HOME_OFF_RTG'] = df['HOME_PTS'] / df['HOME_POSS'] * 100
        
        if 'AWAY_PTS' in df.columns and 'HOME_POSS' in df.columns:
            df['AWAY_OFF_RTG'] = df['AWAY_PTS'] / df['HOME_POSS'] * 100
        
        # Momentum features (if sequential data)
        if 'GAME_DATE' in df.columns:
            df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
            df = df.sort_values('GAME_DATE')
            
            # Rolling averages
            if 'HOME_WIN' in df.columns:
                df['HOME_WIN_STREAK'] = df['HOME_WIN'].rolling(window=5, min_periods=1).mean()
                df['AWAY_WIN_STREAK'] = (1 - df['HOME_WIN']).rolling(window=5, min_periods=1).mean()
        
        # Interaction features
        if all(col in df.columns for col in ['HOME_EFG', 'AWAY_EFG']):
            df['EFG_DIFF'] = df['HOME_EFG'] - df['AWAY_EFG']
        
        if all(col in df.columns for col in ['HOME_TOV', 'AWAY_TOV']):
            df['TOV_DIFF'] = df['HOME_TOV'] - df['AWAY_TOV']
        
        return df
    
    def engineer_player_features(self, player_data: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from player data"""
        df = player_data.copy()
        
        # Efficiency metrics
        if all(col in df.columns for col in ['PTS', 'FGA', 'FTA']):
            df['TS_PCT'] = df['PTS'] / (2 * (df['FGA'] + 0.44 * df['FTA']))
        
        if all(col in df.columns for col in ['AST', 'TOV']):
            df['AST_TO_RATIO'] = df['AST'] / df['TOV'].replace(0, 1)
        
        # Per minute stats
        if 'MIN' in df.columns:
            if 'PTS' in df.columns:
                df['PTS_PER_36'] = df['PTS'] / df['MIN'] * 36
            if 'REB' in df.columns:
                df['REB_PER_36'] = df['REB'] / df['MIN'] * 36
            if 'AST' in df.columns:
                df['AST_PER_36'] = df['AST'] / df['MIN'] * 36
        
        # Advanced metrics
        if all(col in df.columns for col in ['PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'FGM', 'FGA', 'FTM', 'FTA', 'GP', 'MIN']):
            # Simplified PER calculation
            df['PER'] = self._calculate_per(df)
        
        # Position encoding
        if 'POS' in df.columns:
            df = self._encode_positions(df)
        
        return df
    
    def _calculate_per(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Player Efficiency Rating"""
        # This is a simplified version
        uper = (1 / df['MIN']) * (
            df['PTS']
            - df['FGA'] * (1 - df['FGM'] / df['FGA'].replace(0, 1))
            - 0.5 * df['FTA'] * (1 - df['FTM'] / df['FTA'].replace(0, 1))
            + df['AST'] * 0.7
            + df['REB'] * 0.7 * 0.5  # Simplified DRB%
            + df['STL'] * 1.2
            + df['BLK'] * 0.8
            - df['TOV'] * 1.0
        )
        
        return uper * (15 / 20)  # Scale to ~15 average
    
    def _encode_positions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode player positions"""
        position_mapping = {
            'PG': [1, 0, 0, 0, 0],
            'SG': [0, 1, 0, 0, 0],
            'SF': [0, 0, 1, 0, 0],
            'PF': [0, 0, 0, 1, 0],
            'C': [0, 0, 0, 0, 1]
        }
        
        for pos, encoding in position_mapping.items():
            for i, val in enumerate(encoding):
                df[f'POS_{pos}_{i}'] = (df['POS'] == pos).astype(int) * val
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, 
                          feature_cols: List[str]) -> pd.DataFrame:
        """Normalize features using StandardScaler"""
        self.scaler = StandardScaler()
        df_normalized = df.copy()
        
        df_normalized[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        
        return df_normalized
    
    def create_lag_features(self, df: pd.DataFrame, 
                           value_col: str,
                           group_col: str,
                           lags: List[int] = [1, 3, 5]) -> pd.DataFrame:
        """Create lag features for time series data"""
        df_lagged = df.copy()
        df_lagged = df_lagged.sort_values(['GAME_DATE', group_col])
        
        for lag in lags:
            df_lagged[f'{value_col}_LAG_{lag}'] = df_lagged.groupby(group_col)[value_col].shift(lag)
        
        return df_lagged
    
    def calculate_moving_averages(self, df: pd.DataFrame,
                                 value_col: str,
                                 group_col: str,
                                 windows: List[int] = [3, 5, 10]) -> pd.DataFrame:
        """Calculate moving averages"""
        df_ma = df.copy()
        df_ma = df_ma.sort_values(['GAME_DATE', group_col])
        
        for window in windows:
            df_ma[f'{value_col}_MA_{window}'] = (
                df_ma.groupby(group_col)[value_col]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
        
        return df_ma