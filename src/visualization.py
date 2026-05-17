import plotly.grap h_objects as go
import plotly.express as px
import numpy as np
import pandas as pd

def create_radar_chart(categories, values_dict):
    """Create a radar chart for player/team comparison"""
    fig = go.Figure()
    
    for name, values in values_dict.items():
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=name
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=True,
        template='plotly_dark'
    )
    
    return fig

class CourtVisualizer:
    """Visualization tools for basketball court"""
    
    def create_shot_chart(self, shot_data):
        """Create an interactive shot chart"""
        fig = go.Figure()
        
        # Add made shots
        made_shots = shot_data[shot_data['made'] == 1]
        fig.add_trace(go.Scatter(
            x=made_shots['x'],
            y=made_shots['y'],
            mode='markers',
            marker=dict(color='green', size=8, opacity=0.6),
            name='Made',
            hovertemplate='<b>Made Shot</b><br>Location: (%{x}, %{y})<extra></extra>'
        ))
        
        # Add missed shots
        missed_shots = shot_data[shot_data['made'] == 0]
        fig.add_trace(go.Scatter(
            x=missed_shots['x'],
            y=missed_shots['y'],
            mode='markers',
            marker=dict(color='red', size=8, opacity=0.4),
            name='Missed',
            hovertemplate='<b>Missed Shot</b><br>Location: (%{x}, %{y})<extra></extra>'
        ))
        
        # Add court outline (simplified)
        fig.add_shape(type="rect",
                     x0=-250, y0=0, x1=250, y1=400,
                     line=dict(color="white", width=2),
                     fillcolor="rgba(0,0,0,0)")
        
        # Add 3-point line (simplified arc)
        fig.add_shape(type="path",
                     path="M -220 0 Q 0 180 220 0",
                     line=dict(color="white", width=2))
        
        fig.update_layout(
            title="Shot Chart",
            xaxis_range=[-300, 300],
            yaxis_range=[-50, 450],
            showlegend=True,
            template='plotly_dark',
            height=600,
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False)
        )
        
        return fig