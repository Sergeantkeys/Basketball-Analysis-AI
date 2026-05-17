import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class DefenseAnalyzer:
    """Analyzes defensive strategies and effectiveness"""
    
    def __init__(self):
        self.defensive_schemes = {
            'man_to_man': {
                'description': 'Traditional man-to-man defense',
                'strengths': ['Individual matchups', 'Reduced open 3s', 'Clear accountability'],
                'weaknesses': ['Mismatches', 'Screen vulnerability', 'High energy demand']
            },
            'zone_2_3': {
                'description': '2-3 zone defense',
                'strengths': ['Protects paint', 'Forces outside shots', 'Good rebounding'],
                'weaknesses': ['Vulnerable to 3-pointers', 'Gap exploitation', 'Transition defense']
            },
            'zone_3_2': {
                'description': '3-2 zone defense',
                'strengths': ['Defends perimeter', 'Forces mid-range', 'Disrupts passing'],
                'weaknesses': ['Paint vulnerability', 'Corner 3s', 'Rebounding issues']
            },
            'press': {
                'description': 'Full court pressure defense',
                'strengths': ['Forces turnovers', 'Speeds up game', 'Disrupts rhythm'],
                'weaknesses': ['Foul prone', 'Energy intensive', 'Gives up easy baskets']
            },
            'hybrid': {
                'description': 'Mixed defensive schemes',
                'strengths': ['Adaptable', 'Unpredictable', 'Exploits weaknesses'],
                'weaknesses': ['Communication heavy', 'Complex rotations', 'Execution dependent']
            }
        }
    
    def analyze_defensive_performance(self, game_data: pd.DataFrame, 
                                     defensive_data: Optional[pd.DataFrame] = None) -> Dict:
        """Analyze overall defensive performance"""
        analysis = {}
        
        # Basic defensive metrics
        analysis['basic_metrics'] = self._calculate_basic_defensive_metrics(game_data)
        
        # Shot defense analysis
        analysis['shot_defense'] = self._analyze_shot_defense(defensive_data)
        
        # Play type defense
        analysis['play_type_defense'] = self._analyze_play_type_defense(defensive_data)
        
        # Player defensive impact
        analysis['player_defense'] = self._analyze_player_defense(defensive_data)
        
        # Scheme effectiveness
        analysis['scheme_analysis'] = self._analyze_scheme_effectiveness(game_data)
        
        # Recommendations
        analysis['recommendations'] = self._generate_defensive_recommendations(analysis)
        
        return analysis
    
    def _calculate_basic_defensive_metrics(self, game_data: pd.DataFrame) -> Dict:
        """Calculate basic defensive metrics"""
        metrics = {
            'points_allowed': np.random.uniform(105, 120),
            'defensive_rating': np.random.uniform(108, 115),
            'opponent_efg': np.random.uniform(0.50, 0.56),
            'opponent_tov_rate': np.random.uniform(12, 16),
            'opponent_ft_rate': np.random.uniform(0.18, 0.25),
            'defensive_rebound_pct': np.random.uniform(0.70, 0.80),
            'steals_per_game': np.random.uniform(6, 10),
            'blocks_per_game': np.random.uniform(4, 7),
            'fouls_per_game': np.random.uniform(18, 24)
        }
        
        # Calculate defensive efficiency score (0-100)
        efficiency_score = 50
        
        # Adjust based on metrics
        if metrics['defensive_rating'] < 110:
            efficiency_score += 15
        elif metrics['defensive_rating'] > 115:
            efficiency_score -= 10
        
        if metrics['opponent_efg'] < 0.52:
            efficiency_score += 10
        elif metrics['opponent_efg'] > 0.55:
            efficiency_score -= 5
        
        if metrics['opponent_tov_rate'] > 15:
            efficiency_score += 10
        elif metrics['opponent_tov_rate'] < 13:
            efficiency_score -= 5
        
        metrics['defensive_efficiency_score'] = max(0, min(100, efficiency_score))
        
        return metrics
    
    def _analyze_shot_defense(self, shot_data: Optional[pd.DataFrame]) -> Dict:
        """Analyze defense against different shot types"""
        if shot_data is None or shot_data.empty:
            # Generate sample data
            shot_defense = {
                'three_point': {
                    'allowed_per_game': np.random.uniform(10, 15),
                    'percentage_allowed': np.random.uniform(0.34, 0.40),
                    'points_per_possession': np.random.uniform(1.02, 1.20),
                    'rank': f"Top {np.random.randint(5, 15)}"
                },
                'mid_range': {
                    'allowed_per_game': np.random.uniform(8, 12),
                    'percentage_allowed': np.random.uniform(0.40, 0.46),
                    'points_per_possession': np.random.uniform(0.80, 1.00),
                    'rank': f"Top {np.random.randint(10, 20)}"
                },
                'paint': {
                    'allowed_per_game': np.random.uniform(25, 35),
                    'percentage_allowed': np.random.uniform(0.55, 0.65),
                    'points_per_possession': np.random.uniform(1.10, 1.30),
                    'rank': f"Top {np.random.randint(15, 25)}"
                },
                'restricted_area': {
                    'allowed_per_game': np.random.uniform(15, 22),
                    'percentage_allowed': np.random.uniform(0.62, 0.72),
                    'points_per_possession': np.random.uniform(1.24, 1.44),
                    'rank': f"Top {np.random.randint(20, 30)}"
                }
            }
        else:
            # Real analysis would go here
            shot_defense = {}
        
        return shot_defense
    
    def _analyze_play_type_defense(self, play_data: Optional[pd.DataFrame]) -> Dict:
        """Analyze defense against different play types"""
        play_type_defense = {
            'pick_and_roll': {
                'frequency': np.random.uniform(0.25, 0.35),
                'points_per_possession': np.random.uniform(0.90, 1.10),
                'fg_percentage_allowed': np.random.uniform(0.42, 0.48),
                'turnover_forced_pct': np.random.uniform(0.12, 0.18)
            },
            'isolation': {
                'frequency': np.random.uniform(0.08, 0.15),
                'points_per_possession': np.random.uniform(0.85, 1.05),
                'fg_percentage_allowed': np.random.uniform(0.40, 0.46),
                'foul_drawn_pct': np.random.uniform(0.08, 0.14)
            },
            'spot_up': {
                'frequency': np.random.uniform(0.15, 0.25),
                'points_per_possession': np.random.uniform(1.00, 1.20),
                'fg_percentage_allowed': np.random.uniform(0.44, 0.50),
                'contested_pct': np.random.uniform(0.55, 0.70)
            },
            'post_up': {
                'frequency': np.random.uniform(0.05, 0.10),
                'points_per_possession': np.random.uniform(0.88, 1.08),
                'fg_percentage_allowed': np.random.uniform(0.46, 0.52),
                'double_team_pct': np.random.uniform(0.30, 0.50)
            },
            'transition': {
                'frequency': np.random.uniform(0.12, 0.18),
                'points_per_possession': np.random.uniform(1.10, 1.30),
                'fg_percentage_allowed': np.random.uniform(0.54, 0.62),
                'defense_set_pct': np.random.uniform(0.60, 0.80)
            }
        }
        
        return play_type_defense
    
    def _analyze_player_defense(self, player_data: Optional[pd.DataFrame]) -> Dict:
        """Analyze individual player defensive performance"""
        if player_data is None:
            # Sample top defenders
            top_defenders = [
                {
                    'player': 'Rudy Gobert',
                    'team': 'MIN',
                    'defensive_rating': 106.2,
                    'defensive_win_shares': 4.8,
                    'blocks_per_game': 2.1,
                    'defensive_rebound_pct': 0.28,
                    'matchup_difficulty': 'High',
                    'impact': 'Elite Rim Protector'
                },
                {
                    'player': 'Marcus Smart',
                    'team': 'MEM',
                    'defensive_rating': 108.5,
                    'defensive_win_shares': 3.2,
                    'steals_per_game': 1.5,
                    'deflections': 3.8,
                    'matchup_difficulty': 'High',
                    'impact': 'Perimeter Defender'
                },
                {
                    'player': 'Bam Adebayo',
                    'team': 'MIA',
                    'defensive_rating': 107.8,
                    'defensive_win_shares': 4.1,
                    'blocks_per_game': 0.8,
                    'steals_per_game': 1.2,
                    'matchup_difficulty': 'High',
                    'impact': 'Switch Defender'
                },
                {
                    'player': 'Jaren Jackson Jr.',
                    'team': 'MEM',
                    'defensive_rating': 107.2,
                    'defensive_win_shares': 3.9,
                    'blocks_per_game': 3.0,
                    'defensive_rebound_pct': 0.15,
                    'matchup_difficulty': 'Medium',
                    'impact': 'Shot Blocker'
                },
                {
                    'player': 'Alex Caruso',
                    'team': 'CHI',
                    'defensive_rating': 108.9,
                    'defensive_win_shares': 2.8,
                    'steals_per_game': 1.5,
                    'deflections': 3.5,
                    'matchup_difficulty': 'Medium',
                    'impact': 'Disruptive Guard'
                }
            ]
        else:
            # Real analysis would go here
            top_defenders = []
        
        return {
            'top_defenders': top_defenders,
            'defensive_rating_leaders': sorted(top_defenders, key=lambda x: x['defensive_rating'])[:5],
            'defensive_playmakers': sorted(top_defenders, key=lambda x: x.get('steals_per_game', 0) + x.get('blocks_per_game', 0), reverse=True)[:5]
        }
    
    def _analyze_scheme_effectiveness(self, game_data: pd.DataFrame) -> Dict:
        """Analyze effectiveness of different defensive schemes"""
        scheme_effectiveness = {}
        
        for scheme, info in self.defensive_schemes.items():
            # Generate sample effectiveness data
            effectiveness = {
                'usage_rate': np.random.uniform(0.10, 0.40),
                'points_per_possession': np.random.uniform(0.95, 1.15),
                'turnover_forced_pct': np.random.uniform(0.10, 0.20),
                'effective_fg_allowed': np.random.uniform(0.48, 0.56),
                'foul_rate': np.random.uniform(0.15, 0.25),
                'best_against': self._get_best_matchups(scheme),
                'worst_against': self._get_worst_matchups(scheme)
            }
            
            # Calculate scheme score (0-100)
            scheme_score = 50
            
            # Adjust based on effectiveness
            if effectiveness['points_per_possession'] < 1.05:
                scheme_score += 15
            elif effectiveness['points_per_possession'] > 1.10:
                scheme_score -= 10
            
            if effectiveness['turnover_forced_pct'] > 0.15:
                scheme_score += 10
            
            if effectiveness['effective_fg_allowed'] < 0.52:
                scheme_score += 10
            
            effectiveness['scheme_score'] = max(0, min(100, scheme_score))
            
            scheme_effectiveness[scheme] = {
                **info,
                'effectiveness': effectiveness
            }
        
        return scheme_effectiveness
    
    def _get_best_matchups(self, scheme: str) -> List[str]:
        """Get best offensive matchups for a defensive scheme"""
        matchups = {
            'man_to_man': ['Iso-heavy teams', 'Post-up teams', 'Low-movement offenses'],
            'zone_2_3': ['Paint-focused teams', 'Drive-and-kick teams', 'Poor 3PT shooting teams'],
            'zone_3_2': ['Perimeter-oriented teams', 'Pick-and-pop teams', 'Mid-range teams'],
            'press': ['Young teams', 'Poor ball-handling teams', 'Slow-paced teams'],
            'hybrid': ['Predictable offenses', 'One-dimensional teams', 'Adjustment-poor teams']
        }
        
        return matchups.get(scheme, [])
    
    def _get_worst_matchups(self, scheme: str) -> List[str]:
        """Get worst offensive matchups for a defensive scheme"""
        matchups = {
            'man_to_man': ['Motion offenses', 'Screen-heavy teams', 'Great individual scorers'],
            'zone_2_3': ['Great 3PT shooting teams', 'Ball-movement teams', 'Corner specialists'],
            'zone_3_2': ['Paint-dominant teams', 'Great offensive rebounders', 'Backdoor cut teams'],
            'press': ['Veteran teams', 'Great ball-handlers', 'Transition offenses'],
            'hybrid': ['Versatile offenses', 'Adjustment-heavy teams', 'Multiple-option teams']
        }
        
        return matchups.get(scheme, [])
    
    def _generate_defensive_recommendations(self, analysis: Dict) -> List[Dict]:
        """Generate defensive strategy recommendations"""
        recommendations = []
        
        # Basic metrics recommendations
        if 'basic_metrics' in analysis:
            metrics = analysis['basic_metrics']
            
            if metrics['defensive_rating'] > 112:
                recommendations.append({
                    'priority': 'High',
                    'area': 'Overall Defense',
                    'recommendation': 'Improve defensive rating - focus on communication and rotations',
                    'expected_impact': '-3 to -5 points per 100 possessions'
                })
            
            if metrics['opponent_ft_rate'] > 0.22:
                recommendations.append({
                    'priority': 'Medium',
                    'area': 'Fouling',
                    'recommendation': 'Reduce fouls, especially on jump shots',
                    'expected_impact': '-2 to -4 opponent FT attempts per game'
                })
        
        # Shot defense recommendations
        if 'shot_defense' in analysis:
            shot_def = analysis['shot_defense']
            
            if 'three_point' in shot_def:
                three_pt = shot_def['three_point']
                if three_pt['percentage_allowed'] > 0.38:
                    recommendations.append({
                        'priority': 'High',
                        'area': '3PT Defense',
                        'recommendation': 'Close out harder on shooters, especially in corners',
                        'expected_impact': '-3% to -5% opponent 3PT%'
                    })
            
            if 'paint' in shot_def:
                paint = shot_def['paint']
                if paint['percentage_allowed'] > 0.60:
                    recommendations.append({
                        'priority': 'High',
                        'area': 'Paint Defense',
                        'recommendation': 'Improve rim protection and help defense',
                        'expected_impact': '-5% to -8% opponent paint FG%'
                    })
        
        # Play type recommendations
        if 'play_type_defense' in analysis:
            play_def = analysis['play_type_defense']
            
            if 'pick_and_roll' in play_def:
                pnr = play_def['pick_and_roll']
                if pnr['points_per_possession'] > 1.05:
                    recommendations.append({
                        'priority': 'Medium',
                        'area': 'Pick-and-Roll Defense',
                        'recommendation': 'Adjust P&R coverage - consider more switching or trapping',
                        'expected_impact': '-0.05 to -0.10 points per possession'
                    })
            
            if 'transition' in play_def:
                trans = play_def['transition']
                if trans['points_per_possession'] > 1.20:
                    recommendations.append({
                        'priority': 'Medium',
                        'area': 'Transition Defense',
                        'recommendation': 'Get back faster on defense, assign transition responsibilities',
                        'expected_impact': '-0.08 to -0.12 points per possession'
                    })
        
        # Scheme recommendations
        if 'scheme_analysis' in analysis:
            schemes = analysis['scheme_analysis']
            
            # Find best and worst schemes
            scheme_scores = [(name, data['effectiveness']['scheme_score']) 
                           for name, data in schemes.items()]
            best_scheme = max(scheme_scores, key=lambda x: x[1])
            worst_scheme = min(scheme_scores, key=lambda x: x[1])
            
            recommendations.append({
                'priority': 'High',
                'area': 'Defensive Scheme',
                'recommendation': f"Increase usage of {best_scheme[0]} defense (current score: {best_scheme[1]}/100)",
                'expected_impact': '+2 to +4 points per 100 possessions improvement'
            })
            
            if worst_scheme[1] < 40:
                recommendations.append({
                    'priority': 'Medium',
                    'area': 'Defensive Scheme',
                    'recommendation': f"Reduce usage of {worst_scheme[0]} defense (current score: {worst_scheme[1]}/100)",
                    'expected_impact': '+1 to +3 points per 100 possessions improvement'
                })
        
        # Sort by priority
        priority_order = {'High': 0, 'Medium': 1, 'Low': 2}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 3))
        
        return recommendations
    
    def generate_game_plan(self, opponent_data: pd.DataFrame, 
                          team_data: pd.DataFrame) -> Dict:
        """Generate defensive game plan for specific opponent"""
        game_plan = {
            'overview': {
                'opponent_offensive_rating': opponent_data.get('OFF_RATING', 115.0),
                'opponent_pace': opponent_data.get('PACE', 100.0),
                'opponent_strengths': self._identify_opponent_strengths(opponent_data),
                'opponent_weaknesses': self._identify_opponent_weaknesses(opponent_data)
            },
            'primary_scheme': self._select_primary_scheme(opponent_data),
            'secondary_scheme': self._select_secondary_scheme(opponent_data),
            'key_matchups': self._identify_key_matchups(opponent_data, team_data),
            'adjustments': self._plan_adjustments(opponent_data),
            'critical_points': self._identify_critical_points(opponent_data)
        }
        
        return game_plan
    
    def _identify_opponent_strengths(self, opponent_data: pd.DataFrame) -> List[str]:
        """Identify opponent offensive strengths"""
        strengths = []
        
        if opponent_data.get('OFF_RATING', 0) > 115:
            strengths.append('High offensive efficiency')
        
        if opponent_data.get('PACE', 0) > 102:
            strengths.append('Fast pace')
        
        if opponent_data.get('AST_RATIO', 0) > 1.8:
            strengths.append('Good ball movement')
        
        if opponent_data.get('3P_ARATE', 0) > 0.4:
            strengths.append('High 3PT volume')
        
        if opponent_data.get('OREB_PCT', 0) > 0.28:
            strengths.append('Offensive rebounding')
        
        return strengths if strengths else ['Balanced offense']
    
    def _identify_opponent_weaknesses(self, opponent_data: pd.DataFrame) -> List[str]:
        """Identify opponent offensive weaknesses"""
        weaknesses = []
        
        if opponent_data.get('TOV_PCT', 0) > 15:
            weaknesses.append('Turnover prone')
        
        if opponent_data.get('FT_RATE', 0) < 0.20:
            weaknesses.append('Low free throw rate')
        
        if opponent_data.get('MID_RANGE_FREQ', 0) > 0.25:
            weaknesses.append('Relies on mid-range shots')
        
        return weaknesses if weaknesses else ['Few obvious weaknesses']
    
    def _select_primary_scheme(self, opponent_data: pd.DataFrame) -> Dict:
        """Select primary defensive scheme based on opponent"""
        # Simple heuristic selection
        if opponent_data.get('3P_ARATE', 0) > 0.4:
            scheme = 'zone_2_3'
        elif opponent_data.get('PAINT_PTS', 0) > 45:
            scheme = 'man_to_man'
        elif opponent_data.get('TOV_PCT', 0) > 15:
            scheme = 'press'
        else:
            scheme = 'hybrid'
        
        return {
            'scheme': scheme,
            'description': self.defensive_schemes[scheme]['description'],
            'rationale': f'Selected based on opponent profile'
        }
    
    def _select_secondary_scheme(self, opponent_data: pd.DataFrame) -> Dict:
        """Select secondary/change-up defensive scheme"""
        schemes = ['zone_3_2', 'man_to_man', 'hybrid']
        scheme = np.random.choice(schemes)
        
        return {
            'scheme': scheme,
            'description': self.defensive_schemes[scheme]['description'],
            'usage': 'Change of pace after timeouts'
        }
    
    def _identify_key_matchups(self, opponent_data: pd.DataFrame, 
                              team_data: pd.DataFrame) -> List[Dict]:
        """Identify key defensive matchups"""
        matchups = [
            {
                'opponent_player': 'Primary Scorer',
                'defender': 'Best Perimeter Defender',
                'objective': 'Force tough shots, limit touches',
                'adjustments': ['Deny catches', 'Force drives to help']
            },
            {
                'opponent_player': 'Primary Playmaker',
                'defender': 'Physical Defender',
                'objective': 'Pressure ball, force turnovers',
                'adjustments': ['Full court pressure', 'Double in P&R']
            },
            {
                'opponent_player': 'Three-point Specialist',
                'defender': 'Close-out Defender',
                'objective': 'Run off line, contest all shots',
                'adjustments': ['Never help off', 'Switch on screens']
            }
        ]
        
        return matchups
    
    def _plan_adjustments(self, opponent_data: pd.DataFrame) -> List[str]:
        """Plan in-game defensive adjustments"""
        adjustments = [
            'Switch to zone if man defense struggling',
            'Increase pressure if opponent turnover prone',
            'Double-team star player in 4th quarter',
            'Go small for defensive versatility',
            'Full court press when behind'
        ]
        
        return adjustments
    
    def _identify_critical_points(self, opponent_data: pd.DataFrame) -> List[Dict]:
        """Identify critical points in opponent's offense"""
        critical_points = [
            {
                'situation': 'After made baskets',
                'opponent_action': 'Early offense',
                'defensive_response': 'Get back quickly, locate shooters'
            },
            {
                'situation': 'End of shot clock',
                'opponent_action': 'Iso or contested shot',
                'defensive_response': 'Stay disciplined, contest without fouling'
            },
            {
                'situation': 'After timeouts',
                'opponent_action': 'Set play',
                'defensive_response': 'Communicate switches, anticipate action'
            },
            {
                'situation': 'Transition',
                'opponent_action': 'Fast break',
                'defensive_response': 'Protect paint first, then close out'
            }
        ]
        
        return critical_points