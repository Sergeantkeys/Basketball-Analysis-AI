import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ShotAnalyzer:
    """Analyzes shot selection and identifies efficient scoring zones"""
    
    def __init__(self, n_clusters: int = 6):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.scaler = StandardScaler()
        self.cluster_labels = None
        self.cluster_stats = None
        
        # Cluster names based on court positions
        self.cluster_names = [
            'Restricted Area',
            'Paint (Non-RA)',
            'Mid-Range',
            'Corner 3',
            'Wing 3',
            'Top of Key 3'
        ]
    
    def analyze_shots(self, shot_data: pd.DataFrame) -> Dict:
        """Analyze shot data and identify patterns"""
        analysis = {}
        
        # Basic shot statistics
        analysis['basic_stats'] = self._calculate_shot_stats(shot_data)
        
        # Cluster shots to identify zones
        analysis['clusters'] = self._cluster_shots(shot_data)
        
        # Zone efficiency analysis
        analysis['zone_efficiency'] = self._calculate_zone_efficiency(shot_data, analysis['clusters'])
        
        # Player-specific analysis
        analysis['player_analysis'] = self._analyze_player_shots(shot_data)
        
        # Shot type breakdown
        analysis['shot_type_analysis'] = self._analyze_shot_types(shot_data)
        
        # Recommendations
        analysis['recommendations'] = self._generate_recommendations(analysis)
        
        return analysis
    
    def _calculate_shot_stats(self, shot_data: pd.DataFrame) -> Dict:
        """Calculate basic shot statistics"""
        stats = {
            'total_shots': len(shot_data),
            'made_shots': shot_data['made'].sum(),
            'fg_percentage': shot_data['made'].mean(),
            'points_per_shot': (shot_data['made'] * shot_data.get('points', 2)).mean(),
            'average_distance': np.sqrt(shot_data['x']**2 + shot_data['y']**2).mean(),
            'three_point_percentage': None,
            'two_point_percentage': None,
            'paint_percentage': None
        }
        
        # Calculate by shot type if available
        if 'shot_type' in shot_data.columns:
            for shot_type in shot_data['shot_type'].unique():
                type_data = shot_data[shot_data['shot_type'] == shot_type]
                stats[f'{shot_type.lower()}_percentage'] = type_data['made'].mean()
                stats[f'{shot_type.lower()}_frequency'] = len(type_data) / len(shot_data)
        
        return stats
    
    def _cluster_shots(self, shot_data: pd.DataFrame) -> Dict:
        """Cluster shots into zones using K-means"""
        # Prepare features
        features = shot_data[['x', 'y']].copy()
        
        # Add shot made as feature weight
        if 'made' in shot_data.columns:
            features['weight'] = shot_data['made'] * 2 + 0.5  # Weight made shots higher
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Perform clustering
        self.cluster_labels = self.kmeans.fit_predict(features_scaled)
        shot_data['cluster'] = self.cluster_labels
        
        # Calculate cluster statistics
        cluster_stats = {}
        for i in range(self.n_clusters):
            cluster_data = shot_data[shot_data['cluster'] == i]
            
            if len(cluster_data) > 0:
                stats = {
                    'center_x': cluster_data['x'].mean(),
                    'center_y': cluster_data['y'].mean(),
                    'n_shots': len(cluster_data),
                    'fg_percentage': cluster_data['made'].mean(),
                    'points_per_shot': (cluster_data['made'] * cluster_data.get('points', 2)).mean(),
                    'bounds': {
                        'x_min': cluster_data['x'].min(),
                        'x_max': cluster_data['x'].max(),
                        'y_min': cluster_data['y'].min(),
                        'y_max': cluster_data['y'].max()
                    },
                    'name': self.cluster_names[i] if i < len(self.cluster_names) else f'Zone {i+1}'
                }
                
                # Determine shot type distribution
                if 'shot_type' in cluster_data.columns:
                    shot_type_dist = cluster_data['shot_type'].value_counts(normalize=True)
                    stats['shot_type_distribution'] = shot_type_dist.to_dict()
                
                cluster_stats[i] = stats
        
        self.cluster_stats = cluster_stats
        return cluster_stats
    
    def _calculate_zone_efficiency(self, shot_data: pd.DataFrame, clusters: Dict) -> pd.DataFrame:
        """Calculate efficiency metrics for each zone"""
        zone_data = []
        
        for cluster_id, stats in clusters.items():
            zone_data.append({
                'zone_id': cluster_id,
                'zone_name': stats['name'],
                'shots_attempted': stats['n_shots'],
                'fg_percentage': stats['fg_percentage'],
                'points_per_shot': stats['points_per_shot'],
                'expected_points': stats['n_shots'] * stats['points_per_shot'],
                'center_x': stats['center_x'],
                'center_y': stats['center_y']
            })
        
        return pd.DataFrame(zone_data).sort_values('points_per_shot', ascending=False)
    
    def _analyze_player_shots(self, shot_data: pd.DataFrame) -> Dict:
        """Analyze shot patterns by player"""
        if 'player' not in shot_data.columns:
            return {}
        
        player_analysis = {}
        
        for player in shot_data['player'].unique():
            player_data = shot_data[shot_data['player'] == player]
            
            analysis = {
                'total_shots': len(player_data),
                'fg_percentage': player_data['made'].mean(),
                'points_per_shot': (player_data['made'] * player_data.get('points', 2)).mean(),
                'preferred_zones': {},
                'efficiency_by_zone': {}
            }
            
            # Analyze by cluster
            if 'cluster' in player_data.columns:
                for cluster_id in player_data['cluster'].unique():
                    zone_data = player_data[player_data['cluster'] == cluster_id]
                    analysis['preferred_zones'][cluster_id] = len(zone_data) / len(player_data)
                    analysis['efficiency_by_zone'][cluster_id] = zone_data['made'].mean()
            
            player_analysis[player] = analysis
        
        return player_analysis
    
    def _analyze_shot_types(self, shot_data: pd.DataFrame) -> Dict:
        """Analyze efficiency by shot type"""
        if 'shot_type' not in shot_data.columns:
            return {}
        
        shot_type_analysis = {}
        
        for shot_type in shot_data['shot_type'].unique():
            type_data = shot_data[shot_data['shot_type'] == shot_type]
            
            shot_type_analysis[shot_type] = {
                'frequency': len(type_data) / len(shot_data),
                'fg_percentage': type_data['made'].mean(),
                'points_per_shot': (type_data['made'] * type_data.get('points', 2)).mean(),
                'average_distance': np.sqrt(type_data['x']**2 + type_data['y']**2).mean()
            }
        
        return shot_type_analysis
    
    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """Generate shot selection recommendations"""
        recommendations = []
        
        # Zone efficiency recommendations
        if 'zone_efficiency' in analysis:
            zones = analysis['zone_efficiency']
            
            # Find most and least efficient zones
            if not zones.empty:
                most_efficient = zones.iloc[0]
                least_efficient = zones.iloc[-1]
                
                recommendations.append(
                    f"Increase shots from {most_efficient['zone_name']} "
                    f"(Current efficiency: {most_efficient['points_per_shot']:.2f} points per shot)"
                )
                
                if least_efficient['fg_percentage'] < 0.4:
                    recommendations.append(
                        f"Reduce shots from {least_efficient['zone_name']} "
                        f"(Current FG%: {least_efficient['fg_percentage']:.1%})"
                    )
        
        # Shot type recommendations
        if 'shot_type_analysis' in analysis:
            shot_types = analysis['shot_type_analysis']
            
            for shot_type, stats in shot_types.items():
                if stats['points_per_shot'] < 1.0:  # Less than 1 point per shot is inefficient
                    recommendations.append(
                        f"Improve efficiency on {shot_type} shots "
                        f"(Current: {stats['points_per_shot']:.2f} points per shot)"
                    )
        
        # Player-specific recommendations
        if 'player_analysis' in analysis:
            for player, stats in analysis['player_analysis'].items():
                if stats['points_per_shot'] < 1.0:
                    recommendations.append(
                        f"{player}: Work on shot selection to improve efficiency "
                        f"(Current: {stats['points_per_shot']:.2f} points per shot)"
                    )
        
        # Add general recommendations
        recommendations.append("Focus on paint touches to draw fouls and get higher percentage shots")
        recommendations.append("Take more corner 3-pointers (most efficient 3PT location)")
        recommendations.append("Reduce long 2-point attempts (least efficient shot in basketball)")
        
        return recommendations
    
    def create_shot_chart(self, shot_data: pd.DataFrame, 
                         highlight_clusters: bool = True) -> go.Figure:
        """Create interactive shot chart visualization"""
        fig = go.Figure()
        
        # Add court background
        self._add_court_layout(fig)
        
        # Plot shots
        if highlight_clusters and 'cluster' in shot_data.columns:
            # Color by cluster
            for cluster_id in sorted(shot_data['cluster'].unique()):
                cluster_data = shot_data[shot_data['cluster'] == cluster_id]
                
                # Split made and missed shots
                made_shots = cluster_data[cluster_data['made'] == 1]
                missed_shots = cluster_data[cluster_data['made'] == 0]
                
                # Add made shots
                if len(made_shots) > 0:
                    fig.add_trace(go.Scatter(
                        x=made_shots['x'],
                        y=made_shots['y'],
                        mode='markers',
                        marker=dict(
                            color=f'hsl({cluster_id * 60}, 70%, 50%)',
                            size=8,
                            opacity=0.7,
                            symbol='circle'
                        ),
                        name=f'Zone {cluster_id} - Made',
                        hovertemplate='<b>Made Shot</b><br>Zone: %{text}<extra></extra>',
                        text=[self.cluster_names[cluster_id] if cluster_id < len(self.cluster_names) 
                              else f'Zone {cluster_id}'] * len(made_shots)
                    ))
                
                # Add missed shots
                if len(missed_shots) > 0:
                    fig.add_trace(go.Scatter(
                        x=missed_shots['x'],
                        y=missed_shots['y'],
                        mode='markers',
                        marker=dict(
                            color=f'hsl({cluster_id * 60}, 70%, 50%)',
                            size=8,
                            opacity=0.3,
                            symbol='x'
                        ),
                        name=f'Zone {cluster_id} - Missed',
                        hovertemplate='<b>Missed Shot</b><br>Zone: %{text}<extra></extra>',
                        text=[self.cluster_names[cluster_id] if cluster_id < len(self.cluster_names) 
                              else f'Zone {cluster_id}'] * len(missed_shots)
                    ))
        else:
            # Simple made/missed distinction
            made_shots = shot_data[shot_data['made'] == 1]
            missed_shots = shot_data[shot_data['made'] == 0]
            
            fig.add_trace(go.Scatter(
                x=made_shots['x'],
                y=made_shots['y'],
                mode='markers',
                marker=dict(color='green', size=6, opacity=0.6),
                name='Made',
                hovertemplate='<b>Made Shot</b><extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=missed_shots['x'],
                y=missed_shots['y'],
                mode='markers',
                marker=dict(color='red', size=6, opacity=0.4),
                name='Missed',
                hovertemplate='<b>Missed Shot</b><extra></extra>'
            ))
        
        # Add cluster centers if available
        if self.cluster_stats:
            centers_x = [stats['center_x'] for stats in self.cluster_stats.values()]
            centers_y = [stats['center_y'] for stats in self.cluster_stats.values()]
            names = [stats['name'] for stats in self.cluster_stats.values()]
            
            fig.add_trace(go.Scatter(
                x=centers_x,
                y=centers_y,
                mode='markers+text',
                marker=dict(color='yellow', size=12, symbol='diamond'),
                text=names,
                textposition='top center',
                name='Zone Centers',
                hovertemplate='<b>Zone Center: %{text}</b><br>FG%: %{customdata[0]:.1%}<extra></extra>',
                customdata=[[stats['fg_percentage']] for stats in self.cluster_stats.values()]
            ))
        
        # Update layout
        fig.update_layout(
            title='Shot Chart with Scoring Zones',
            xaxis=dict(
                range=[-300, 300],
                showgrid=False,
                zeroline=False,
                visible=False
            ),
            yaxis=dict(
                range=[-50, 450],
                showgrid=False,
                zeroline=False,
                visible=False
            ),
            showlegend=True,
            plot_bgcolor='rgba(0,100,0,0.3)',  # Court color
            height=600,
            width=800
        )
        
        return fig
    
    def _add_court_layout(self, fig: go.Figure):
        """Add basketball court layout to figure"""
        # Court outline
        fig.add_shape(
            type="rect",
            x0=-250, y0=0, x1=250, y1=400,
            line=dict(color="white", width=2),
            fillcolor="rgba(0,0,0,0)"
        )
        
        # 3-point line (simplified arc)
        fig.add_shape(
            type="path",
            path="M -220 0 Q 0 180 220 0 L 220 -5 Q 0 175 -220 -5 Z",
            line=dict(color="white", width=2),
            fillcolor="rgba(0,0,0,0)"
        )
        
        # Paint (key)
        fig.add_shape(
            type="rect",
            x0=-80, y0=0, x1=80, y1=190,
            line=dict(color="white", width=2),
            fillcolor="rgba(0,0,0,0)"
        )
        
        # Free throw line
        fig.add_shape(
            type="line",
            x0=-80, y0=190, x1=80, y1=190,
            line=dict(color="white", width=2)
        )
        
        # Restricted area arc
        fig.add_shape(
            type="path",
            path="M -60 0 A 60 60 0 0 1 60 0",
            line=dict(color="white", width=2),
            fillcolor="rgba(0,0,0,0)"
        )
        
        # Backboard
        fig.add_shape(
            type="rect",
            x0=-30, y1=392.5, x1=30, y0=397.5,
            line=dict(color="white", width=2),
            fillcolor="white"
        )
        
        # Rim
        fig.add_shape(
            type="circle",
            x0=-7.5, y0=395, x1=7.5, y1=410,
            line=dict(color="orange", width=2),
            fillcolor="rgba(0,0,0,0)"
        )