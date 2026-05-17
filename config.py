import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent

# Directory paths
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
MODEL_DIR = BASE_DIR / "models" / "trained"
STATIC_DIR = BASE_DIR / "static"
NOTEBOOK_DIR = BASE_DIR / "notebooks"
SRC_DIR = BASE_DIR / "src"

# NBA API Configuration
NBA_API_BASE = "https://stats.nba.com/stats"
NBA_API_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Referer': 'https://www.nba.com/',
    'Origin': 'https://www.nba.com',
    'Connection': 'keep-alive',
    'Pragma': 'no-cache',
    'Cache-Control': 'no-cache'
}

# Model Configuration
MODEL_CONFIG = {
    'win_predictor': {
        'features': [
            'home_efg', 'away_efg',
            'home_tov_rate', 'away_tov_rate',
            'home_reb_rate', 'away_reb_rate',
            'home_ft_rate', 'away_ft_rate',
            'home_rest_days', 'away_rest_days',
            'home_last5_wins', 'away_last5_wins'
        ],
        'target': 'home_win',
        'model_type': 'xgboost',
        'accuracy_threshold': 0.75,
        'cross_validation_folds': 5
    },
    'shot_analyzer': {
        'n_clusters': 6,
        'features': ['x_coord', 'y_coord', 'shot_made', 'shot_type'],
        'cluster_names': [
            'High Efficiency Paint',
            'Corner 3',
            'Wing 3',
            'Mid-Range',
            'Low Efficiency Paint',
            'Top of Key 3'
        ]
    },
    'lineup_optimizer': {
        'n_simulations': 10000,
        'time_limit_seconds': 5,
        'improvement_target': 0.15,
        'lineup_size': 5,
        'max_players_pool': 12
    }
}

# Visualization Settings
VIZ_CONFIG = {
    'court_dimensions': {
        'length': 94,
        'width': 50,
        'three_point_line': 23.75,
        'paint_width': 16,
        'paint_length': 19
    },
    'colors': {
        'primary': '#17408B',      # NBA Blue
        'secondary': '#C9082A',    # NBA Red
        'success': '#1DB954',      # Green for success
        'warning': '#FFA500',      # Orange for warning
        'danger': '#FF0000',       # Red for danger
        'court': '#006400',        # Dark green for court
        'lines': '#FFFFFF'         # White for lines
    },
    'plot_style': 'plotly_dark'
}

# Data Collection Settings
DATA_CONFIG = {
    'seasons': ['2023-24', '2022-23', '2021-22'],
    'game_types': ['Regular Season', 'Playoffs'],
    'update_frequency': 3600,  # seconds
    'batch_size': 100,
    'max_retries': 3
}

# Logging Configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'detailed': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        },
        'simple': {
            'format': '%(levelname)s - %(message)s'
        }
    },
    'handlers': {
        'file_app': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(LOG_DIR / 'app.log'),
            'maxBytes': 10485760,  # 10MB
            'backupCount': 5,
            'formatter': 'detailed',
            'level': 'INFO'
        },
        'file_data': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(LOG_DIR / 'data_collection.log'),
            'maxBytes': 10485760,
            'backupCount': 5,
            'formatter': 'detailed',
            'level': 'INFO'
        },
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
            'level': 'INFO'
        }
    },
    'loggers': {
        'app': {
            'handlers': ['file_app', 'console'],
            'level': 'INFO',
            'propagate': False
        },
        'data_collector': {
            'handlers': ['file_data', 'console'],
            'level': 'INFO',
            'propagate': False
        }
    }
}

# Team Information
TEAMS = {
    'ATL': {'name': 'Atlanta Hawks', 'conference': 'East'},
    'BOS': {'name': 'Boston Celtics', 'conference': 'East'},
    'BKN': {'name': 'Brooklyn Nets', 'conference': 'East'},
    'CHA': {'name': 'Charlotte Hornets', 'conference': 'East'},
    'CHI': {'name': 'Chicago Bulls', 'conference': 'East'},
    'CLE': {'name': 'Cleveland Cavaliers', 'conference': 'East'},
    'DAL': {'name': 'Dallas Mavericks', 'conference': 'West'},
    'DEN': {'name': 'Denver Nuggets', 'conference': 'West'},
    'DET': {'name': 'Detroit Pistons', 'conference': 'East'},
    'GSW': {'name': 'Golden State Warriors', 'conference': 'West'},
    'HOU': {'name': 'Houston Rockets', 'conference': 'West'},
    'IND': {'name': 'Indiana Pacers', 'conference': 'East'},
    'LAC': {'name': 'LA Clippers', 'conference': 'West'},
    'LAL': {'name': 'Los Angeles Lakers', 'conference': 'West'},
    'MEM': {'name': 'Memphis Grizzlies', 'conference': 'West'},
    'MIA': {'name': 'Miami Heat', 'conference': 'East'},
    'MIL': {'name': 'Milwaukee Bucks', 'conference': 'East'},
    'MIN': {'name': 'Minnesota Timberwolves', 'conference': 'West'},
    'NOP': {'name': 'New Orleans Pelicans', 'conference': 'West'},
    'NYK': {'name': 'New York Knicks', 'conference': 'East'},
    'OKC': {'name': 'Oklahoma City Thunder', 'conference': 'West'},
    'ORL': {'name': 'Orlando Magic', 'conference': 'East'},
    'PHI': {'name': 'Philadelphia 76ers', 'conference': 'East'},
    'PHX': {'name': 'Phoenix Suns', 'conference': 'West'},
    'POR': {'name': 'Portland Trail Blazers', 'conference': 'West'},
    'SAC': {'name': 'Sacramento Kings', 'conference': 'West'},
    'SAS': {'name': 'San Antonio Spurs', 'conference': 'West'},
    'TOR': {'name': 'Toronto Raptors', 'conference': 'East'},
    'UTA': {'name': 'Utah Jazz', 'conference': 'West'},
    'WAS': {'name': 'Washington Wizards', 'conference': 'East'}
}

# Create directories if they don't exist
for directory in [DATA_DIR, LOG_DIR, MODEL_DIR, STATIC_DIR, NOTEBOOK_DIR, SRC_DIR]:
    directory.mkdir(parents=True, exist_ok=True)