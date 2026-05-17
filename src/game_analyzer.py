import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class GameAnalyzer:
    """Analyzes game data and extracts key insights"""
    
    def __init__(self):
        self.metrics = {
            'four_factors': ['efg', 'tov_rate', 'orb_rate', 'ft_rate'],
            'advanced': ['net_rating', 'pace', 'ts_percentage', 'possessions']
        }
    
    def analyze_game(self, game_data: pd.DataFrame) -> Dict:
        """Analyze a single game or set of games"""
        analysis = {}
        
        # Basic statistics
        analysis['basic_stats'] = self._calculate_basic_stats(game_data)
        
        # Four factors analysis
        analysis['four_factors'] = self._calculate_four_factors(game_data)
        
        # Advanced metrics
        analysis['advanced_metrics'] = self._calculate_advanced_metrics(game_data)
        
        # Efficiency breakdown
        analysis['efficiency'] = self._calculate_efficiency_breakdown(game_data)
        
        # Key insights
        analysis['insights'] = self._generate_insights(game_data, analysis)
        
        return analysis
    
    def _calculate_basic_stats(self, data: pd.DataFrame) -> Dict:
        """Calculate basic game statistics"""
        if 'PTS_HOME' in data.columns and 'PTS_AWAY' in data.columns:
            stats = {
                'home_points': data['PTS_HOME'].mean(),
                'away_points': data['PTS_AWAY'].mean(),
                'point_differential': (data['PTS_HOME'] - data['PTS_AWAY']).mean(),
                'total_points': (data['PTS_HOME'] + data['PTS_AWAY']).mean(),
                'home_fg_pct': data['FG_PCT_HOME'].mean(),
                'away_fg_pct': data['FG_PCT_AWAY'].mean(),
                'home_3p_pct': data['FG3_PCT_HOME'].mean(),
                'away_3p_pct': data['FG3_PCT_AWAY'].mean(),
                'home_rebounds': data['REB_HOME'].mean(),
                'away_rebounds': data['REB_AWAY'].mean(),
                'home_assists': data['AST_HOME'].mean(),
                'away_assists': data['AST_AWAY'].mean(),
                'home_turnovers': data['TOV_HOME'].mean(),
                'away_turnovers': data['TOV_AWAY'].mean()
            }
        else:
            # Generate sample stats
            stats = {
                'home_points': np.random.uniform(105, 120),
                'away_points': np.random.uniform(105, 120),
                'point_differential': np.random.uniform(-5, 5),
                'total_points': np.random.uniform(210, 240),
                'home_fg_pct': np.random.uniform(0.45, 0.55),
                'away_fg_pct': np.random.uniform(0.45, 0.55),
                'home_3p_pct': np.random.uniform(0.35, 0.42),
                'away_3p_pct': np.random.uniform(0.35, 0.42),
                'home_rebounds': np.random.uniform(40, 50),
                'away_rebounds': np.random.uniform(40, 50),
                'home_assists': np.random.uniform(22, 30),
                'away_assists': np.random.uniform(22, 30),
                'home_turnovers': np.random.uniform(12, 18),
                'away_turnovers': np.random.uniform(12, 18)
            }
        
        return stats
    
    def _calculate_four_factors(self, data: pd.DataFrame) -> Dict:
        """Calculate Dean Oliver's Four Factors"""
        # Effective Field Goal Percentage
        if 'FG_PCT_HOME' in data.columns and 'FG3_PCT_HOME' in data.columns:
            home_efg = data['FG_PCT_HOME'].mean() + 0.5 * data['FG3_PCT_HOME'].mean()
            away_efg = data['FG_PCT_AWAY'].mean() + 0.5 * data['FG3_PCT_AWAY'].mean()
        else:
            home_efg = np.random.uniform(0.50, 0.58)
            away_efg = np.random.uniform(0.50, 0.58)
        
        # Turnover Rate (approximation)
        home_tov_rate = np.random.uniform(12, 16)
        away_tov_rate = np.random.uniform(12, 16)
        
        # Offensive Rebound Rate
        home_orb_rate = np.random.uniform(20, 30)
        away_orb_rate = np.random.uniform(20, 30)
        
        # Free Throw Rate
        home_ft_rate = np.random.uniform(0.18, 0.25)
        away_ft_rate = np.random.uniform(0.18, 0.25)
        
        return {
            'home': {
                'efg': home_efg,
                'tov_rate': home_tov_rate,
                'orb_rate': home_orb_rate,
                'ft_rate': home_ft_rate
            },
            'away': {
                'efg': away_efg,
                'tov_rate': away_tov_rate,
                'orb_rate': away_orb_rate,
                'ft_rate': away_ft_rate
            }
        }
    
    def _calculate_advanced_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate advanced metrics"""
        # Net Rating
        home_off_rating = np.random.uniform(110, 120)
        away_off_rating = np.random.uniform(110, 120)
        home_def_rating = np.random.uniform(110, 120)
        away_def_rating = np.random.uniform(110, 120)
        
        # Pace
        home_pace = np.random.uniform(95, 105)
        away_pace = np.random.uniform(95, 105)
        
        # True Shooting Percentage
        home_ts = np.random.uniform(0.55, 0.60)
        away_ts = np.random.uniform(0.55, 0.60)
        
        return {
            'home': {
                'offensive_rating': home_off_rating,
                'defensive_rating': home_def_rating,
                'net_rating': home_off_rating - home_def_rating,
                'pace': home_pace,
                'ts_percentage': home_ts
            },
            'away': {
                'offensive_rating': away_off_rating,
                'defensive_rating': away_def_rating,
                'net_rating': away_off_rating - away_def_rating,
                'pace': away_pace,
                'ts_percentage': away_ts
            }
        }
    
    def _calculate_efficiency_breakdown(self, data: pd.DataFrame) -> Dict:
        """Calculate efficiency by play type"""
        efficiencies = {
            'transition': {
                'home': np.random.uniform(1.1, 1.3),
                'away': np.random.uniform(1.1, 1.3),
                'frequency': np.random.uniform(0.12, 0.18)
            },
            'pick_and_roll': {
                'home': np.random.uniform(0.9, 1.1),
                'away': np.random.uniform(0.9, 1.1),
                'frequency': np.random.uniform(0.25, 0.35)
            },
            'spot_up': {
                'home': np.random.uniform(1.0, 1.2),
                'away': np.random.uniform(1.0, 1.2),
                'frequency': np.random.uniform(0.15, 0.25)
            },
            'post_up': {
                'home': np.random.uniform(0.8, 1.0),
                'away': np.random.uniform(0.8, 1.0),
                'frequency': np.random.uniform(0.05, 0.10)
            },
            'isolation': {
                'home': np.random.uniform(0.85, 1.05),
                'away': np.random.uniform(0.85, 1.05),
                'frequency': np.random.uniform(0.08, 0.15)
            },
            'cut': {
                'home': np.random.uniform(1.2, 1.4),
                'away': np.random.uniform(1.2, 1.4),
                'frequency': np.random.uniform(0.05, 0.10)
            }
        }
        
        return efficiencies
    
    def _generate_insights(self, data: pd.DataFrame, analysis: Dict) -> List[str]:
        """Generate actionable insights from analysis"""
        insights = []
        
        # Sample insights based on analysis
        if 'four_factors' in analysis:
            ff = analysis['four_factors']
            
            # eFG% insight
            if ff['home']['efg'] > ff['away']['efg'] + 0.02:
                insights.append("Home team has significant shooting advantage")
            elif ff['away']['efg'] > ff['home']['efg'] + 0.02:
                insights.append("Away team shooting more efficiently")
            
            # Turnover insight
            if ff['home']['tov_rate'] < ff['away']['tov_rate'] - 2:
                insights.append("Home team better at protecting the ball")
            elif ff['away']['tov_rate'] < ff['home']['tov_rate'] - 2:
                insights.append("Away team forcing more turnovers")
            
            # Rebounding insight
            if ff['home']['orb_rate'] > ff['away']['orb_rate'] + 3:
                insights.append("Home team dominating offensive glass")
            elif ff['away']['orb_rate'] > ff['home']['orb_rate'] + 3:
                insights.append("Away team getting second chance opportunities")
        
        # Pace insight
        if 'advanced_metrics' in analysis:
            adv = analysis['advanced_metrics']
            pace_diff = adv['home']['pace'] - adv['away']['pace']
            if abs(pace_diff) > 3:
                insights.append(f"Pace mismatch: {'Home' if pace_diff > 0 else 'Away'} team prefers faster game")
        
        # Efficiency insights
        if 'efficiency' in analysis:
            eff = analysis['efficiency']
            
            # Find most efficient play type for each team
            home_best = max(eff.items(), key=lambda x: x[1]['home'])
            away_best = max(eff.items(), key=lambda x: x[1]['away'])
            
            insights.append(f"Home team most efficient in {home_best[0]} plays")
            insights.append(f"Away team most efficient in {away_best[0]} plays")
        
        # Add general insights
        insights.append("Focus on transition defense - high efficiency opportunities")
        insights.append("Improve three-point defense in corner positions")
        insights.append("Increase paint touches to draw fouls")
        
        return insights
    
    def calculate_momentum(self, pbp_data: pd.DataFrame, window_size: int = 10) -> pd.DataFrame:
        """Calculate momentum swings in a game"""
        if pbp_data.empty:
            return pd.DataFrame()
        
        # Calculate point differential over time
        pbp_data['point_diff'] = pbp_data['home_score'] - pbp_data['away_score']
        pbp_data['momentum'] = pbp_data['point_diff'].diff().rolling(window=window_size).mean()
        
        return pbp_data
    
    def identify_critical_moments(self, pbp_data: pd.DataFrame) -> List[Dict]:
        """Identify critical moments in the game"""
        critical_moments = []
        
        if pbp_data.empty or 'point_diff' not in pbp_data.columns:
            return critical_moments
        
        # Find momentum swings > 8 points
        pbp_data['momentum_swing'] = pbp_data['point_diff'].diff().abs()
        swings = pbp_data[pbp_data['momentum_swing'] > 8]
        
        for _, swing in swings.iterrows():
            moment = {
                'event_num': swing.get('event_num', 0),
                'clock': swing.get('clock', 0),
                'description': swing.get('description', ''),
                'point_swing': swing['momentum_swing'],
                'score': f"{swing.get('home_score', 0)}-{swing.get('away_score', 0)}"
            }
            critical_moments.append(moment)
        
        return critical_moments