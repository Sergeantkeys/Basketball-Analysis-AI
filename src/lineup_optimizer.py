import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import itertools
import time
import logging
from dataclasses import dataclass
from collections import defaultdict

logger = logging.getLogger(__name__)

@dataclass
class Player:
    """Player data structure"""
    name: str
    position: str
    minutes: float
    offensive_rating: float
    defensive_rating: float
    usage_rate: float
    ts_percentage: float
    assist_rate: float
    rebound_rate: float
    three_point_rate: float
    strengths: List[str]
    weaknesses: List[str]

@dataclass
class Lineup:
    """Lineup data structure"""
    players: List[Player]
    offensive_rating: float
    defensive_rating: float
    net_rating: float
    pace: float
    synergy_score: float
    strengths: List[str]
    weaknesses: List[str]

class LineupOptimizer:
    """Optimizes basketball lineups using combinatorial optimization"""
    
    def __init__(self):
        self.players = {}
        self.lineup_cache = {}
        self.optimization_time = 0
        self.simulation_count = 0
        
        # Position requirements
        self.position_requirements = {
            'PG': (1, 2),  # Min, Max
            'SG': (1, 2),
            'SF': (1, 2),
            'PF': (1, 2),
            'C': (1, 2)
        }
        
        # Optimization weights
        self.weights = {
            'offensive_rating': 0.35,
            'defensive_rating': 0.35,
            'synergy': 0.15,
            'balance': 0.10,
            'fatigue': 0.05
        }
    
    def load_players(self, player_data: pd.DataFrame):
        """Load player data into optimizer"""
        for _, row in player_data.iterrows():
            player = Player(
                name=row['PLAYER_NAME'],
                position=self._determine_position(row),
                minutes=row.get('MIN', 30.0),
                offensive_rating=row.get('OFF_RATING', 110.0),
                defensive_rating=row.get('DEF_RATING', 110.0),
                usage_rate=row.get('USG_PCT', 0.20),
                ts_percentage=row.get('TS_PCT', 0.55),
                assist_rate=row.get('AST_PCT', 0.15),
                rebound_rate=row.get('REB_PCT', 0.10),
                three_point_rate=row.get('FG3A_RATE', 0.35),
                strengths=self._identify_strengths(row),
                weaknesses=self._identify_weaknesses(row)
            )
            self.players[player.name] = player
        
        logger.info(f"Loaded {len(self.players)} players")
    
    def _determine_position(self, player_stats: pd.Series) -> str:
        """Determine player's primary position based on stats"""
        # Simplified position determination
        positions = ['PG', 'SG', 'SF', 'PF', 'C']
        return np.random.choice(positions)  # In reality, use actual position data
    
    def _identify_strengths(self, player_stats: pd.Series) -> List[str]:
        """Identify player strengths"""
        strengths = []
        
        if player_stats.get('TS_PCT', 0) > 0.60:
            strengths.append('Efficient Scorer')
        if player_stats.get('AST_PCT', 0) > 0.25:
            strengths.append('Playmaker')
        if player_stats.get('REB_PCT', 0) > 0.15:
            strengths.append('Rebounder')
        if player_stats.get('STL_PCT', 0) > 0.02:
            strengths.append('Defender')
        if player_stats.get('FG3_PCT', 0) > 0.38:
            strengths.append('3PT Shooter')
        
        return strengths if strengths else ['Versatile']
    
    def _identify_weaknesses(self, player_stats: pd.Series) -> List[str]:
        """Identify player weaknesses"""
        weaknesses = []
        
        if player_stats.get('TOV_PCT', 0) > 0.15:
            weaknesses.append('Turnover Prone')
        if player_stats.get('FG3_PCT', 0) < 0.33:
            weaknesses.append('Poor 3PT Shooter')
        if player_stats.get('FT_PCT', 0) < 0.70:
            weaknesses.append('Poor FT Shooter')
        
        return weaknesses if weaknesses else ['None Significant']
    
    def optimize_lineups(self, 
                        player_names: List[str],
                        n_lineups: int = 10,
                        target_metric: str = 'net_rating',
                        max_minutes: int = 36,
                        time_limit: int = 5) -> List[Lineup]:
        """Optimize lineups from available players"""
        logger.info(f"Optimizing {n_lineups} lineups from {len(player_names)} players")
        
        start_time = time.time()
        self.simulation_count = 0
        
        # Filter players
        available_players = [self.players[name] for name in player_names if name in self.players]
        
        if len(available_players) < 5:
            logger.warning(f"Only {len(available_players)} players available. Need at least 5.")
            return []
        
        # Generate candidate lineups
        candidate_lineups = self._generate_candidate_lineups(
            available_players, 
            target_metric,
            max_minutes
        )
        
        # Evaluate lineups
        evaluated_lineups = []
        for lineup_players in candidate_lineups:
            if time.time() - start_time > time_limit:
                logger.warning(f"Time limit reached after {self.simulation_count} simulations")
                break
            
            lineup = self._evaluate_lineup(lineup_players)
            evaluated_lineups.append(lineup)
            self.simulation_count += 1
        
        # Sort by target metric
        if target_metric == 'net_rating':
            evaluated_lineups.sort(key=lambda x: x.net_rating, reverse=True)
        elif target_metric == 'offensive_rating':
            evaluated_lineups.sort(key=lambda x: x.offensive_rating, reverse=True)
        elif target_metric == 'defensive_rating':
            evaluated_lineups.sort(key=lambda x: x.defensive_rating)
        
        self.optimization_time = time.time() - start_time
        
        logger.info(f"Generated {len(evaluated_lineups)} lineups in {self.optimization_time:.2f}s")
        
        return evaluated_lineups[:n_lineups]
    
    def _generate_candidate_lineups(self, 
                                   players: List[Player],
                                   target_metric: str,
                                   max_minutes: int) -> List[List[Player]]:
        """Generate candidate lineups using heuristic approach"""
        candidate_lineups = []
        
        # Method 1: Position-balanced lineups
        for _ in range(1000):
            lineup = self._create_balanced_lineup(players)
            if lineup and self._validate_lineup(lineup, max_minutes):
                candidate_lineups.append(lineup)
        
        # Method 2: Best players by metric
        if target_metric == 'offensive_rating':
            sorted_players = sorted(players, key=lambda p: p.offensive_rating, reverse=True)
        elif target_metric == 'defensive_rating':
            sorted_players = sorted(players, key=lambda p: p.defensive_rating)
        else:
            sorted_players = sorted(players, key=lambda p: p.offensive_rating - p.defensive_rating, reverse=True)
        
        # Take top players
        top_lineup = sorted_players[:5]
        if self._validate_lineup(top_lineup, max_minutes):
            candidate_lineups.append(top_lineup)
        
        # Method 3: Random sampling (for diversity)
        for _ in range(1000):
            lineup = np.random.choice(players, 5, replace=False).tolist()
            if self._validate_lineup(lineup, max_minutes):
                candidate_lineups.append(lineup)
        
        # Remove duplicates
        unique_lineups = []
        seen = set()
        for lineup in candidate_lineups:
            lineup_key = tuple(sorted(p.name for p in lineup))
            if lineup_key not in seen:
                seen.add(lineup_key)
                unique_lineups.append(lineup)
        
        return unique_lineups[:10000]  # Limit to 10,000 lineups
    
    def _create_balanced_lineup(self, players: List[Player]) -> List[Player]:
        """Create a position-balanced lineup"""
        # Group players by position
        positions = defaultdict(list)
        for player in players:
            positions[player.position].append(player)
        
        # Try to build balanced lineup
        lineup = []
        for pos, (min_pos, max_pos) in self.position_requirements.items():
            if positions[pos]:
                selected = np.random.choice(positions[pos], 
                                          min(len(positions[pos]), max_pos), 
                                          replace=False)
                lineup.extend(selected)
        
        # Fill remaining spots with best available players
        if len(lineup) < 5:
            remaining_players = [p for p in players if p not in lineup]
            needed = 5 - len(lineup)
            if needed <= len(remaining_players):
                additional = np.random.choice(remaining_players, needed, replace=False)
                lineup.extend(additional)
        
        return lineup if len(lineup) == 5 else None
    
    def _validate_lineup(self, lineup: List[Player], max_minutes: int) -> bool:
        """Validate if lineup meets constraints"""
        # Check size
        if len(lineup) != 5:
            return False
        
        # Check position distribution
        pos_counts = defaultdict(int)
        for player in lineup:
            pos_counts[player.position] += 1
        
        for pos, (min_pos, max_pos) in self.position_requirements.items():
            if not (min_pos <= pos_counts.get(pos, 0) <= max_pos):
                return False
        
        # Check minutes constraint
        total_minutes = sum(p.minutes for p in lineup)
        if total_minutes > max_minutes * 5:  # 5 players * max minutes
            return False
        
        # Check for duplicates
        player_names = [p.name for p in lineup]
        if len(set(player_names)) != 5:
            return False
        
        return True
    
    def _evaluate_lineup(self, players: List[Player]) -> Lineup:
        """Evaluate a lineup and calculate metrics"""
        # Calculate aggregate metrics
        off_rating = np.mean([p.offensive_rating for p in players])
        def_rating = np.mean([p.defensive_rating for p in players])
        net_rating = off_rating - def_rating
        
        # Calculate synergy
        synergy = self._calculate_synergy(players)
        
        # Calculate pace (simplified)
        pace = 100 + np.mean([p.usage_rate * 20 for p in players])
        
        # Identify lineup strengths and weaknesses
        strengths, weaknesses = self._analyze_lineup_characteristics(players)
        
        return Lineup(
            players=players,
            offensive_rating=off_rating,
            defensive_rating=def_rating,
            net_rating=net_rating,
            pace=pace,
            synergy_score=synergy,
            strengths=strengths,
            weaknesses=weaknesses
        )
    
    def _calculate_synergy(self, players: List[Player]) -> float:
        """Calculate lineup synergy score (0-100)"""
        synergy_score = 50  # Base score
        
        # Position complementarity
        positions = [p.position for p in players]
        unique_positions = len(set(positions))
        synergy_score += unique_positions * 5  # More position diversity = better
        
        # Skill complementarity
        skills = {
            'shooting': sum(1 for p in players if '3PT Shooter' in p.strengths),
            'playmaking': sum(1 for p in players if 'Playmaker' in p.strengths),
            'defense': sum(1 for p in players if 'Defender' in p.strengths),
            'rebounding': sum(1 for p in players if 'Rebounder' in p.strengths)
        }
        
        # Balance bonus
        for skill, count in skills.items():
            if count >= 2:  # At least 2 players with each skill
                synergy_score += 10
            elif count == 0:  # Missing a key skill
                synergy_score -= 5
        
        # Usage rate balance
        usage_rates = [p.usage_rate for p in players]
        usage_std = np.std(usage_rates)
        if usage_std < 0.05:  # Well-balanced usage
            synergy_score += 15
        elif usage_std > 0.15:  # Imbalanced usage
            synergy_score -= 10
        
        # Clamp score between 0 and 100
        return max(0, min(100, synergy_score))
    
    def _analyze_lineup_characteristics(self, players: List[Player]) -> Tuple[List[str], List[str]]:
        """Analyze lineup strengths and weaknesses"""
        strengths = []
        weaknesses = []
        
        # Aggregate skills
        all_strengths = [strength for p in players for strength in p.strengths]
        all_weaknesses = [weakness for p in players for weakness in p.weaknesses]
        
        # Count occurrences
        strength_counts = defaultdict(int)
        weakness_counts = defaultdict(int)
        
        for strength in all_strengths:
            strength_counts[strength] += 1
        
        for weakness in all_weaknesses:
            weakness_counts[weakness] += 1
        
        # Identify significant strengths (at least 3 players)
        for strength, count in strength_counts.items():
            if count >= 3:
                strengths.append(f"{strength} ({count} players)")
        
        # Identify significant weaknesses (at least 3 players)
        for weakness, count in weakness_counts.items():
            if count >= 3 and weakness != 'None Significant':
                weaknesses.append(f"{weakness} ({count} players)")
        
        # Add lineup-specific analysis
        avg_ts = np.mean([p.ts_percentage for p in players])
        if avg_ts > 0.60:
            strengths.append("High Efficiency Scoring")
        elif avg_ts < 0.55:
            weaknesses.append("Below Average Scoring Efficiency")
        
        # Ensure we have at least one strength/weakness
        if not strengths:
            strengths.append("Well-Rounded")
        if not weaknesses:
            weaknesses.append("No Major Weaknesses")
        
        return strengths, weaknesses
    
    def get_optimization_stats(self) -> Dict:
        """Get optimization statistics"""
        return {
            'simulation_count': self.simulation_count,
            'optimization_time': self.optimization_time,
            'simulations_per_second': self.simulation_count / max(0.001, self.optimization_time),
            'player_count': len(self.players)
        }
    
    def compare_lineups(self, lineup1: Lineup, lineup2: Lineup) -> Dict:
        """Compare two lineups"""
        comparison = {
            'lineup1': {
                'players': [p.name for p in lineup1.players],
                'offensive_rating': lineup1.offensive_rating,
                'defensive_rating': lineup1.defensive_rating,
                'net_rating': lineup1.net_rating,
                'synergy': lineup1.synergy_score,
                'strengths': lineup1.strengths,
                'weaknesses': lineup1.weaknesses
            },
            'lineup2': {
                'players': [p.name for p in lineup2.players],
                'offensive_rating': lineup2.offensive_rating,
                'defensive_rating': lineup2.defensive_rating,
                'net_rating': lineup2.net_rating,
                'synergy': lineup2.synergy_score,
                'strengths': lineup2.strengths,
                'weaknesses': lineup2.weaknesses
            },
            'differences': {
                'net_rating_diff': lineup1.net_rating - lineup2.net_rating,
                'offensive_rating_diff': lineup1.offensive_rating - lineup2.offensive_rating,
                'defensive_rating_diff': lineup2.defensive_rating - lineup1.defensive_rating,  # Lower is better
                'synergy_diff': lineup1.synergy_score - lineup2.synergy_score
            }
        }
        
        return comparison