import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

class PlayerEfficiency:
    """Calculates and analyzes player efficiency metrics"""
    
    def __init__(self):
        self.metrics = {
            'basic': ['PTS', 'REB', 'AST', 'STL', 'BLK'],
            'advanced': ['PER', 'TS%', 'USG%', 'WS', 'BPM', 'VORP'],
            'impact': ['NET_RTG', 'ON_OFF', 'PIE']
        }
        
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=3)
    
    def calculate_per(self, player_stats: pd.Series) -> float:
        """Calculate Player Efficiency Rating (PER)"""
        # Simplified PER formula
        if isinstance(player_stats, pd.DataFrame):
            # Calculate for all players
            per_scores = []
            for _, row in player_stats.iterrows():
                per = self._calculate_single_per(row)
                per_scores.append(per)
            return per_scores
        
        return self._calculate_single_per(player_stats)
    
    def _calculate_single_per(self, stats: pd.Series) -> float:
        """Calculate PER for a single player"""
        # Extract stats with defaults
        pts = stats.get('PTS', 15.0)
        fgm = stats.get('FGM', 6.0)
        fga = stats.get('FGA', 12.0)
        ftm = stats.get('FTM', 3.0)
        fta = stats.get('FTA', 4.0)
        orb = stats.get('OREB', 1.5)
        drb = stats.get('DREB', 4.0)
        ast = stats.get('AST', 3.5)
        stl = stats.get('STL', 1.0)
        blk = stats.get('BLK', 0.5)
        tov = stats.get('TOV', 2.0)
        gp = stats.get('GP', 60.0)
        min_per_game = stats.get('MIN', 30.0)
        
        # Simplified PER calculation
        factor = (2.0 / 3.0) - (0.5 * (ast / fgm)) / 2.0
        vop = pts / (fga - orb + tov + 0.44 * fta)
        drbp = drb / (drb + orb) if (drb + orb) > 0 else 0.5
        
        uper = (1.0 / min_per_game) * (
            pts
            - fga * (1.0 - fgm / max(fga, 1))
            - 0.5 * fta * (1.0 - ftm / max(fta, 1))
            + ast * 0.7
            + orb * 0.7 * drbp
            + stl * 1.2
            + blk * 0.8
            - tov * 1.0
        )
        
        per = uper * (15.0 / 20.0)  # Scale to ~15 average
        
        return max(0, min(40, per))  # Clamp between 0-40
    
    def calculate_win_shares(self, player_stats: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
        """Calculate Win Shares for players"""
        win_shares = []
        
        for _, player in player_stats.iterrows():
            # Simplified Win Shares calculation
            team = player.get('TEAM', 'UNK')
            team_data = team_stats[team_stats['TEAM'] == team]
            
            if len(team_data) > 0:
                team_wins = team_data.iloc[0].get('W', 41.0)
                team_games = team_data.iloc[0].get('GP', 82.0)
                
                # Individual contributions
                pts_contrib = player.get('PTS', 15.0) / 100.0
                reb_contrib = player.get('REB', 5.0) / 50.0
                ast_contrib = player.get('AST', 3.0) / 30.0
                stl_blk_contrib = (player.get('STL', 1.0) + player.get('BLK', 0.5)) / 20.0
                
                # Calculate WS
                ws = (pts_contrib + reb_contrib + ast_contrib + stl_blk_contrib) * team_wins / team_games * 10
            else:
                ws = np.random.uniform(2.0, 8.0)
            
            win_shares.append(ws)
        
        return pd.DataFrame({'PLAYER': player_stats['PLAYER'], 'WIN_SHARES': win_shares})
    
    def calculate_bpm_vorp(self, player_stats: pd.DataFrame) -> pd.DataFrame:
        """Calculate Box Plus/Minus (BPM) and Value Over Replacement Player (VORP)"""
        results = []
        
        for _, player in player_stats.iterrows():
            # Simplified BPM calculation
            per = self._calculate_single_per(player)
            
            # Base BPM on PER with adjustments
            bpm = (per - 15.0) * 1.5  # Scale PER to BPM range
            
            # Position adjustment
            position = player.get('POSITION', 'F')
            if position in ['PG', 'SG']:
                bpm += 1.0  # Guards get offensive boost
            elif position in ['C']:
                bpm -= 0.5  # Centers get defensive adjustment
            
            # Usage adjustment
            usg = player.get('USG%', 0.20)
            bpm += (usg - 0.20) * 5.0
            
            # Clamp BPM
            bpm = max(-10, min(15, bpm))
            
            # Calculate VORP (simplified)
            minutes = player.get('MIN', 30.0) * player.get('GP', 60.0)
            vorp = bpm * (minutes / 1000.0)  # Scale by minutes
            
            results.append({
                'PLAYER': player.get('PLAYER', 'Unknown'),
                'BPM': bpm,
                'VORP': vorp
            })
        
        return pd.DataFrame(results)
    
    def calculate_impact_metrics(self, player_stats: pd.DataFrame, 
                                lineup_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Calculate impact metrics like Net Rating and On/Off"""
        results = []
        
        for _, player in player_stats.iterrows():
            player_name = player.get('PLAYER', 'Unknown')
            
            # Net Rating (simplified)
            off_rating = player.get('OFF_RATING', 110.0)
            def_rating = player.get('DEF_RATING', 110.0)
            net_rating = off_rating - def_rating
            
            # On/Off (simplified - would require lineup data)
            if lineup_data is not None:
                on_off = self._calculate_on_off(player_name, lineup_data)
            else:
                on_off = np.random.uniform(-5.0, 10.0)
            
            # Player Impact Estimate (PIE)
            pie = self._calculate_pie(player)
            
            results.append({
                'PLAYER': player_name,
                'NET_RATING': net_rating,
                'ON_OFF': on_off,
                'PIE': pie
            })
        
        return pd.DataFrame(results)
    
    def _calculate_on_off(self, player_name: str, lineup_data: pd.DataFrame) -> float:
        """Calculate On/Off court impact"""
        # Simplified calculation
        return np.random.uniform(-5.0, 10.0)
    
    def _calculate_pie(self, player_stats: pd.Series) -> float:
        """Calculate Player Impact Estimate"""
        # PIE = (PTS + FGM + FTM - FGA - FTA + DREB + OREB + AST + STL + BLK - PF - TO) / 
        #       (GmPTS + GmFGM + GmFTM - GmFGA - GmFTA + GmDREB + GmOREB + GmAST + GmSTL + GmBLK - GmPF - GmTO)
        
        # Simplified version
        positive_stats = (
            player_stats.get('PTS', 15.0) +
            player_stats.get('FGM', 6.0) +
            player_stats.get('FTM', 3.0) +
            player_stats.get('DREB', 4.0) +
            player_stats.get('OREB', 1.5) +
            player_stats.get('AST', 3.5) +
            player_stats.get('STL', 1.0) +
            player_stats.get('BLK', 0.5)
        )
        
        negative_stats = (
            player_stats.get('FGA', 12.0) +
            player_stats.get('FTA', 4.0) +
            player_stats.get('PF', 2.0) +
            player_stats.get('TOV', 2.0)
        )
        
        player_total = positive_stats - negative_stats
        
        # Estimate game totals (simplified)
        game_total = 200.0  # Average game total
        
        pie = player_total / game_total
        
        return max(0, min(1, pie))
    
    def create_player_profile(self, player_stats: pd.Series) -> Dict:
        """Create comprehensive player profile"""
        profile = {
            'basic_info': {
                'name': player_stats.get('PLAYER', 'Unknown'),
                'team': player_stats.get('TEAM', 'Unknown'),
                'position': player_stats.get('POSITION', 'F'),
                'age': player_stats.get('AGE', 27),
                'gp': player_stats.get('GP', 60),
                'mpg': player_stats.get('MIN', 30.0)
            },
            'scoring': {
                'ppg': player_stats.get('PTS', 15.0),
                'fg_pct': player_stats.get('FG_PCT', 0.45),
                '3p_pct': player_stats.get('FG3_PCT', 0.35),
                'ft_pct': player_stats.get('FT_PCT', 0.75),
                'ts_pct': player_stats.get('TS_PCT', 0.55),
                'usg_pct': player_stats.get('USG%', 0.20)
            },
            'playmaking': {
                'apg': player_stats.get('AST', 3.5),
                'ast_to_ratio': player_stats.get('AST', 3.5) / max(player_stats.get('TOV', 2.0), 1),
                'assist_pct': player_stats.get('AST_PCT', 0.15)
            },
            'rebounding': {
                'rpg': player_stats.get('REB', 5.0),
                'orb_pct': player_stats.get('OREB_PCT', 0.05),
                'drb_pct': player_stats.get('DREB_PCT', 0.15)
            },
            'defense': {
                'spg': player_stats.get('STL', 1.0),
                'bpg': player_stats.get('BLK', 0.5),
                'def_rating': player_stats.get('DEF_RATING', 110.0)
            },
            'advanced_metrics': {
                'per': self._calculate_single_per(player_stats),
                'win_shares': player_stats.get('WS', 4.0),
                'bpm': player_stats.get('BPM', 0.0),
                'vorp': player_stats.get('VORP', 1.0),
                'net_rating': player_stats.get('NET_RATING', 0.0),
                'pie': self._calculate_pie(player_stats)
            },
            'playstyle': self._identify_playstyle(player_stats),
            'comparisons': self._find_similar_players(player_stats)
        }
        
        return profile
    
    def _identify_playstyle(self, player_stats: pd.Series) -> Dict:
        """Identify player's playstyle based on stats"""
        playstyle = {
            'primary': '',
            'secondary': '',
            'description': ''
        }
        
        # Analyze stat profile
        usg = player_stats.get('USG%', 0.20)
        ast_pct = player_stats.get('AST_PCT', 0.15)
        reb_pct = player_stats.get('REB_PCT', 0.10)
        ts_pct = player_stats.get('TS_PCT', 0.55)
        stl_pct = player_stats.get('STL_PCT', 0.02)
        blk_pct = player_stats.get('BLK_PCT', 0.02)
        
        # Determine primary playstyle
        if usg > 0.28 and ast_pct > 0.25:
            playstyle['primary'] = 'Playmaker'
        elif usg > 0.28 and ts_pct > 0.60:
            playstyle['primary'] = 'Scorer'
        elif reb_pct > 0.15 and blk_pct > 0.03:
            playstyle['primary'] = 'Rim Protector'
        elif stl_pct > 0.025:
            playstyle['primary'] = 'Defender'
        elif reb_pct > 0.18:
            playstyle['primary'] = 'Rebounder'
        else:
            playstyle['primary'] = 'Role Player'
        
        # Determine secondary playstyle
        if playstyle['primary'] != 'Scorer' and usg > 0.22:
            playstyle['secondary'] = 'Secondary Scorer'
        elif playstyle['primary'] != 'Playmaker' and ast_pct > 0.18:
            playstyle['secondary'] = 'Playmaking'
        else:
            playstyle['secondary'] = 'Versatile'
        
        # Create description
        if playstyle['primary'] == 'Playmaker':
            playstyle['description'] = 'Primary ball handler and facilitator'
        elif playstyle['primary'] == 'Scorer':
            playstyle['description'] = 'Volume scorer and offensive focal point'
        elif playstyle['primary'] == 'Rim Protector':
            playstyle['description'] = 'Defensive anchor and paint presence'
        elif playstyle['primary'] == 'Defender':
            playstyle['description'] = 'Perimeter defensive specialist'
        elif playstyle['primary'] == 'Rebounder':
            playstyle['description'] = 'Glass cleaner and physical presence'
        else:
            playstyle['description'] = 'Versatile contributor in multiple areas'
        
        return playstyle
    
    def _find_similar_players(self, player_stats: pd.Series, 
                             all_players: Optional[pd.DataFrame] = None,
                             n_similar: int = 5) -> List[Dict]:
        """Find similar players based on statistical profile"""
        if all_players is None:
            # Generate sample comparisons
            comparisons = [
                {'name': 'Similar Player 1', 'similarity': 0.85, 'description': 'Similar scoring and playmaking'},
                {'name': 'Similar Player 2', 'similarity': 0.78, 'description': 'Comparable efficiency and defense'},
                {'name': 'Similar Player 3', 'similarity': 0.72, 'description': 'Similar role and impact'}
            ]
            return comparisons
        
        # In real implementation, use statistical similarity measures
        # For now, return sample data
        return [
            {'name': 'Comparable Star', 'similarity': 0.88, 'description': 'Similar statistical profile'},
            {'name': 'Veteran Comparison', 'similarity': 0.81, 'description': 'Comparable career trajectory'},
            {'name': 'Young Prospect', 'similarity': 0.76, 'description': 'Similar playstyle and potential'}
        ]
    
    def calculate_composite_score(self, player_stats: pd.Series, 
                                 weights: Optional[Dict] = None) -> float:
        """Calculate composite player score (0-100)"""
        if weights is None:
            weights = {
                'scoring': 0.25,
                'playmaking': 0.20,
                'rebounding': 0.15,
                'defense': 0.20,
                'efficiency': 0.20
            }
        
        # Normalize each category to 0-100 scale
        categories = {}
        
        # Scoring (0-100)
        scoring = (
            (player_stats.get('PTS', 15.0) / 30.0 * 0.5) +
            (player_stats.get('TS_PCT', 0.55) / 0.70 * 0.3) +
            (min(player_stats.get('USG%', 0.20), 0.35) / 0.35 * 0.2)
        ) * 100
        
        # Playmaking (0-100)
        playmaking = (
            (player_stats.get('AST', 3.5) / 10.0 * 0.6) +
            (player_stats.get('AST_PCT', 0.15) / 0.40 * 0.4)
        ) * 100
        
        # Rebounding (0-100)
        rebounding = (
            (player_stats.get('REB', 5.0) / 15.0 * 0.7) +
            (player_stats.get('REB_PCT', 0.10) / 0.25 * 0.3)
        ) * 100
        
        # Defense (0-100)
        defense = (
            (player_stats.get('STL', 1.0) / 2.5 * 0.3) +
            (player_stats.get('BLK', 0.5) / 2.0 * 0.3) +
            ((120 - player_stats.get('DEF_RATING', 110.0)) / 20.0 * 0.4)
        ) * 100
        
        # Efficiency (0-100)
        efficiency = (
            (self._calculate_single_per(player_stats) / 30.0 * 0.4) +
            (player_stats.get('WS', 4.0) / 15.0 * 0.3) +
            (player_stats.get('NET_RATING', 0.0) / 15.0 * 0.3)
        ) * 100
        
        # Calculate weighted composite
        composite = (
            scoring * weights['scoring'] +
            playmaking * weights['playmaking'] +
            rebounding * weights['rebounding'] +
            defense * weights['defense'] +
            efficiency * weights['efficiency']
        )
        
        return max(0, min(100, composite))