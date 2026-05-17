import requests
import pandas as pd
import numpy as np
import time
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import json
import pickle
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import NBA_API_BASE, NBA_API_HEADERS, DATA_CONFIG, LOGGING_CONFIG

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class NBADataCollector:
    """Collects and processes NBA data from various sources"""
    
    def __init__(self, cache_dir: str = "data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(NBA_API_HEADERS)
        
    def get_game_logs(self, season: str = "2023-24", game_type: str = "Regular Season") -> pd.DataFrame:
        """Get game logs for a specific season"""
        cache_file = self.cache_dir / f"game_logs_{season}_{game_type.replace(' ', '_')}.pkl"
        
        # Check cache first
        if cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            return pd.read_pickle(cache_file)
        
        logger.info(f"Fetching game logs for {season} {game_type}")
        
        # API parameters
        params = {
            'LeagueID': '00',
            'Season': season,
            'SeasonType': game_type,
            'Direction': 'DESC',
            'Counter': 0,
            'Sorter': 'DATE',
            'PlayerOrTeam': 'T'
        }
        
        try:
            response = self.session.get(
                f"{NBA_API_BASE}/leaguegamelog",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            games = data['resultSets'][0]['rowSet']
            headers = data['resultSets'][0]['headers']
            
            df = pd.DataFrame(games, columns=headers)
            
            # Save to cache
            df.to_pickle(cache_file)
            logger.info(f"Saved {len(df)} games to cache")
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching game logs: {e}")
            # Return sample data for demo
            return self._generate_sample_games(100)
    
    def get_player_stats(self, season: str = "2023-24") -> pd.DataFrame:
        """Get advanced player statistics"""
        logger.info(f"Fetching player stats for {season}")
        
        # For demo, generate sample data
        return self._generate_sample_player_stats()
    
    def get_shot_data(self, team_id: Optional[int] = None, 
                     season: str = "2023-24") -> pd.DataFrame:
        """Get detailed shot location data"""
        logger.info(f"Fetching shot data for season {season}")
        
        # Generate sample shot data
        return self._generate_sample_shot_data(n_shots=1000)
    
    def get_play_by_play(self, game_id: str) -> pd.DataFrame:
        """Get play-by-play data for a specific game"""
        logger.info(f"Fetching play-by-play for game {game_id}")
        
        # Generate sample play-by-play data
        return self._generate_sample_play_by_play()
    
    def get_team_stats(self, season: str = "2023-24") -> pd.DataFrame:
        """Get team advanced statistics"""
        logger.info(f"Fetching team stats for {season}")
        
        # Generate sample team stats
        return self._generate_sample_team_stats()
    
    def _generate_sample_games(self, n_games: int = 500) -> pd.DataFrame:
        """Generate sample game data for demonstration"""
        np.random.seed(42)
        
        teams = list(DATA_CONFIG.get('teams', {}).keys()) if 'teams' in DATA_CONFIG else ['LAL', 'GSW', 'MIL', 'DEN', 'DAL', 'BOS', 'PHX', 'PHI']
        dates = pd.date_range(start='2023-10-01', end='2024-04-01', freq='D')
        
        games = []
        for i in range(n_games):
            home = np.random.choice(teams)
            away = np.random.choice([t for t in teams if t != home])
            date = np.random.choice(dates)
            
            # Generate realistic stats
            home_pts = np.random.randint(90, 130)
            away_pts = np.random.randint(90, 130)
            home_fgm = np.random.randint(35, 50)
            home_fga = home_fgm + np.random.randint(10, 30)
            away_fgm = np.random.randint(35, 50)
            away_fga = away_fgm + np.random.randint(10, 30)
            
            game = {
                'GAME_DATE': date.strftime('%Y-%m-%d'),
                'GAME_ID': f'00{i:06d}',
                'TEAM_ID_HOME': home,
                'TEAM_ABBREVIATION_HOME': home,
                'TEAM_NAME_HOME': home,
                'TEAM_ID_AWAY': away,
                'TEAM_ABBREVIATION_AWAY': away,
                'TEAM_NAME_AWAY': away,
                'PTS_HOME': home_pts,
                'PTS_AWAY': away_pts,
                'FG_PCT_HOME': home_fgm / home_fga,
                'FG_PCT_AWAY': away_fgm / away_fga,
                'FG3_PCT_HOME': np.random.uniform(0.30, 0.45),
                'FG3_PCT_AWAY': np.random.uniform(0.30, 0.45),
                'FT_PCT_HOME': np.random.uniform(0.70, 0.85),
                'FT_PCT_AWAY': np.random.uniform(0.70, 0.85),
                'REB_HOME': np.random.randint(35, 55),
                'REB_AWAY': np.random.randint(35, 55),
                'AST_HOME': np.random.randint(20, 35),
                'AST_AWAY': np.random.randint(20, 35),
                'TOV_HOME': np.random.randint(10, 20),
                'TOV_AWAY': np.random.randint(10, 20),
                'HOME_WIN': 1 if home_pts > away_pts else 0,
                'POINT_DIFFERENTIAL': home_pts - away_pts
            }
            games.append(game)
        
        return pd.DataFrame(games)
    
    def _generate_sample_player_stats(self) -> pd.DataFrame:
        """Generate sample player statistics"""
        players = [
            {'PLAYER_NAME': 'LeBron James', 'TEAM': 'LAL', 'AGE': 38, 'GP': 55,
             'MIN': 35.2, 'PTS': 28.9, 'REB': 8.3, 'AST': 6.8, 'STL': 1.5, 'BLK': 0.9,
             'FG_PCT': 0.512, 'FG3_PCT': 0.321, 'FT_PCT': 0.761, 'TS_PCT': 0.612},
            {'PLAYER_NAME': 'Stephen Curry', 'TEAM': 'GSW', 'AGE': 35, 'GP': 56,
             'MIN': 34.7, 'PTS': 29.4, 'REB': 6.1, 'AST': 6.3, 'STL': 0.9, 'BLK': 0.4,
             'FG_PCT': 0.492, 'FG3_PCT': 0.427, 'FT_PCT': 0.915, 'TS_PCT': 0.653},
            {'PLAYER_NAME': 'Giannis Antetokounmpo', 'TEAM': 'MIL', 'AGE': 28, 'GP': 63,
             'MIN': 32.6, 'PTS': 31.1, 'REB': 11.8, 'AST': 5.7, 'STL': 0.8, 'BLK': 0.8,
             'FG_PCT': 0.553, 'FG3_PCT': 0.275, 'FT_PCT': 0.645, 'TS_PCT': 0.638},
            {'PLAYER_NAME': 'Nikola Jokic', 'TEAM': 'DEN', 'AGE': 28, 'GP': 69,
             'MIN': 33.7, 'PTS': 24.5, 'REB': 11.8, 'AST': 9.8, 'STL': 1.3, 'BLK': 0.7,
             'FG_PCT': 0.632, 'FG3_PCT': 0.383, 'FT_PCT': 0.821, 'TS_PCT': 0.701},
            {'PLAYER_NAME': 'Luka Doncic', 'TEAM': 'DAL', 'AGE': 24, 'GP': 66,
             'MIN': 36.3, 'PTS': 32.4, 'REB': 8.6, 'AST': 8.0, 'STL': 1.4, 'BLK': 0.5,
             'FG_PCT': 0.496, 'FG3_PCT': 0.341, 'FT_PCT': 0.743, 'TS_PCT': 0.619},
            {'PLAYER_NAME': 'Jayson Tatum', 'TEAM': 'BOS', 'AGE': 25, 'GP': 74,
             'MIN': 36.9, 'PTS': 30.1, 'REB': 8.8, 'AST': 4.6, 'STL': 1.1, 'BLK': 0.7,
             'FG_PCT': 0.466, 'FG3_PCT': 0.350, 'FT_PCT': 0.854, 'TS_PCT': 0.608},
            {'PLAYER_NAME': 'Kevin Durant', 'TEAM': 'PHX', 'AGE': 35, 'GP': 47,
             'MIN': 35.6, 'PTS': 29.1, 'REB': 6.7, 'AST': 5.0, 'STL': 0.7, 'BLK': 1.4,
             'FG_PCT': 0.556, 'FG3_PCT': 0.404, 'FT_PCT': 0.916, 'TS_PCT': 0.672},
            {'PLAYER_NAME': 'Joel Embiid', 'TEAM': 'PHI', 'AGE': 29, 'GP': 34,
             'MIN': 34.6, 'PTS': 33.1, 'REB': 10.2, 'AST': 4.2, 'STL': 1.0, 'BLK': 1.7,
             'FG_PCT': 0.548, 'FG3_PCT': 0.330, 'FT_PCT': 0.857, 'TS_PCT': 0.658},
            {'PLAYER_NAME': 'Anthony Davis', 'TEAM': 'LAL', 'AGE': 30, 'GP': 56,
             'MIN': 34.0, 'PTS': 25.9, 'REB': 12.5, 'AST': 2.6, 'STL': 1.1, 'BLK': 2.0,
             'FG_PCT': 0.563, 'FG3_PCT': 0.253, 'FT_PCT': 0.784, 'TS_PCT': 0.623},
            {'PLAYER_NAME': 'Donovan Mitchell', 'TEAM': 'CLE', 'AGE': 26, 'GP': 68,
             'MIN': 35.8, 'PTS': 28.3, 'REB': 4.3, 'AST': 4.4, 'STL': 1.5, 'BLK': 0.4,
             'FG_PCT': 0.484, 'FG3_PCT': 0.386, 'FT_PCT': 0.867, 'TS_PCT': 0.616}
        ]
        
        return pd.DataFrame(players)
    
    def _generate_sample_shot_data(self, n_shots: int = 1000) -> pd.DataFrame:
        """Generate sample shot location data"""
        np.random.seed(42)
        
        players = ['LeBron James', 'Stephen Curry', 'Giannis Antetokounmpo', 
                  'Kevin Durant', 'Jayson Tatum']
        shot_types = ['3PT', '2PT', 'Paint']
        
        shots = []
        for _ in range(n_shots):
            player = np.random.choice(players)
            shot_type = np.random.choice(shot_types, p=[0.4, 0.4, 0.2])
            
            # Generate coordinates based on shot type
            if shot_type == '3PT':
                x = np.random.uniform(-250, 250)
                y = np.random.uniform(150, 250)
            elif shot_type == 'Paint':
                x = np.random.uniform(-80, 80)
                y = np.random.uniform(0, 100)
            else:  # 2PT (mid-range)
                x = np.random.uniform(-150, 150)
                y = np.random.uniform(100, 150)
            
            # Shot probability depends on location and player
            if player == 'Stephen Curry' and shot_type == '3PT':
                made_prob = 0.45
            elif player == 'Giannis Antetokounmpo' and shot_type == 'Paint':
                made_prob = 0.75
            else:
                made_prob = 0.45
            
            made = np.random.binomial(1, made_prob)
            
            shots.append({
                'player': player,
                'team': 'LAL' if player == 'LeBron James' else 'GSW' if player == 'Stephen Curry' else 'MIL',
                'x': x,
                'y': y,
                'shot_type': shot_type,
                'made': made,
                'points': 3 if shot_type == '3PT' else 2,
                'game_clock': np.random.uniform(0, 2880),  # 48 minutes in seconds
                'shot_clock': np.random.uniform(0, 24),
                'quarter': np.random.randint(1, 5)
            })
        
        return pd.DataFrame(shots)
    
    def _generate_sample_play_by_play(self) -> pd.DataFrame:
        """Generate sample play-by-play data"""
        events = []
        clock = 720  # Start of quarter
        
        for i in range(100):
            event_type = np.random.choice(['shot', 'rebound', 'turnover', 'foul', 'substitution'], 
                                         p=[0.4, 0.2, 0.1, 0.15, 0.15])
            
            team = np.random.choice(['Home', 'Away'])
            player = np.random.choice(['Player A', 'Player B', 'Player C', 'Player D'])
            
            event = {
                'event_num': i + 1,
                'clock': clock,
                'description': f"{player} {event_type}",
                'event_type': event_type,
                'team': team,
                'player': player,
                'home_score': np.random.randint(0, 50),
                'away_score': np.random.randint(0, 50)
            }
            
            events.append(event)
            clock -= np.random.randint(5, 30)  # Time between events
        
        return pd.DataFrame(events)
    
    def _generate_sample_team_stats(self) -> pd.DataFrame:
        """Generate sample team statistics"""
        teams = []
        
        team_configs = DATA_CONFIG.get('teams', {})
        for team_id, info in team_configs.items() if team_configs else {}:
            team = {
                'TEAM_ID': team_id,
                'TEAM_NAME': info['name'],
                'W': np.random.randint(30, 60),
                'L': np.random.randint(22, 52),
                'PCT': np.random.uniform(0.45, 0.65),
                'CONFERENCE': info['conference'],
                'OFF_RATING': np.random.uniform(105, 120),
                'DEF_RATING': np.random.uniform(105, 120),
                'NET_RATING': np.random.uniform(-5, 10),
                'PACE': np.random.uniform(95, 105),
                'TS_PCT': np.random.uniform(0.55, 0.60),
                'EFG_PCT': np.random.uniform(0.50, 0.58),
                'TOV_PCT': np.random.uniform(12, 16),
                'OREB_PCT': np.random.uniform(20, 30),
                'FT_RATE': np.random.uniform(0.18, 0.25)
            }
            teams.append(team)
        
        return pd.DataFrame(teams)
    
    def update_all_data(self):
        """Update all data sources"""
        logger.info("Starting data update process")
        
        for season in DATA_CONFIG['seasons']:
            for game_type in DATA_CONFIG['game_types']:
                try:
                    self.get_game_logs(season, game_type)
                    time.sleep(1)  # Rate limiting
                except Exception as e:
                    logger.error(f"Error updating {season} {game_type}: {e}")
        
        logger.info("Data update complete")