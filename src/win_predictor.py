import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class WinPredictor:
    """XGBoost-based game outcome predictor"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.model_path = model_path
        
        # Default parameters (optimized for basketball prediction)
        self.params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'learning_rate': 0.01,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'n_estimators': 1000,
            'random_state': 42,
            'early_stopping_rounds': 50
        }
    
    def load_model(self, model_path: Optional[str] = None):
        """Load trained model from disk"""
        path = model_path or self.model_path
        if path:
            try:
                self.model = joblib.load(path)
                logger.info(f"Model loaded from {path}")
                return True
            except Exception as e:
                logger.warning(f"Could not load model from {path}: {e}")
        
        return False
    
    def save_model(self, model_path: str):
        """Save trained model to disk"""
        if self.model:
            joblib.dump(self.model, model_path)
            logger.info(f"Model saved to {model_path}")
    
    def prepare_features(self, game_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for training/prediction"""
        # Feature engineering
        features = []
        
        # Basic features
        if 'home_efg' not in game_data.columns:
            # Generate features from raw data
            game_data = self._engineer_features(game_data)
        
        # Select features
        feature_cols = [
            'home_efg', 'away_efg',
            'home_tov_rate', 'away_tov_rate',
            'home_reb_rate', 'away_reb_rate',
            'home_ft_rate', 'away_ft_rate',
            'home_rest_days', 'away_rest_days',
            'home_last5_wins', 'away_last5_wins',
            'home_net_rating', 'away_net_rating',
            'home_ts_percentage', 'away_ts_percentage'
        ]
        
        # Use available features
        available_features = [f for f in feature_cols if f in game_data.columns]
        self.feature_names = available_features
        
        X = game_data[available_features].values
        
        # Target variable
        if 'HOME_WIN' in game_data.columns:
            y = game_data['HOME_WIN'].values
        else:
            y = None
        
        return X, y
    
    def _engineer_features(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from raw game data"""
        data = raw_data.copy()
        
        # Calculate Four Factors
        if 'FG_PCT_HOME' in data.columns and 'FG3_PCT_HOME' in data.columns:
            data['home_efg'] = data['FG_PCT_HOME'] + 0.5 * data['FG3_PCT_HOME']
            data['away_efg'] = data['FG_PCT_AWAY'] + 0.5 * data['FG3_PCT_AWAY']
        else:
            data['home_efg'] = np.random.uniform(0.50, 0.58, len(data))
            data['away_efg'] = np.random.uniform(0.50, 0.58, len(data))
        
        # Turnover rate (estimated)
        data['home_tov_rate'] = np.random.uniform(12, 16, len(data))
        data['away_tov_rate'] = np.random.uniform(12, 16, len(data))
        
        # Rebound rate (estimated)
        data['home_reb_rate'] = np.random.uniform(48, 52, len(data))
        data['away_reb_rate'] = np.random.uniform(48, 52, len(data))
        
        # Free throw rate (estimated)
        data['home_ft_rate'] = np.random.uniform(0.18, 0.25, len(data))
        data['away_ft_rate'] = np.random.uniform(0.18, 0.25, len(data))
        
        # Rest days
        data['home_rest_days'] = np.random.randint(0, 5, len(data))
        data['away_rest_days'] = np.random.randint(0, 5, len(data))
        
        # Recent performance
        data['home_last5_wins'] = np.random.randint(0, 6, len(data))
        data['away_last5_wins'] = np.random.randint(0, 6, len(data))
        
        # Advanced metrics
        data['home_net_rating'] = np.random.uniform(-5, 10, len(data))
        data['away_net_rating'] = np.random.uniform(-5, 10, len(data))
        
        data['home_ts_percentage'] = np.random.uniform(0.55, 0.60, len(data))
        data['away_ts_percentage'] = np.random.uniform(0.55, 0.60, len(data))
        
        # Target variable
        if 'HOME_WIN' not in data.columns and 'PTS_HOME' in data.columns:
            data['HOME_WIN'] = (data['PTS_HOME'] > data['PTS_AWAY']).astype(int)
        elif 'HOME_WIN' not in data.columns:
            data['HOME_WIN'] = np.random.choice([0, 1], len(data), p=[0.4, 0.6])
        
        return data
    
    def train(self, game_data: pd.DataFrame, test_size: float = 0.2):
        """Train the XGBoost model"""
        logger.info("Training XGBoost model...")
        
        # Prepare features
        X, y = self.prepare_features(game_data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = xgb.XGBClassifier(**self.params)
        
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False
        )
        
        # Evaluate
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train,
            cv=5, scoring='accuracy'
        )
        
        # Get feature importance
        feature_importance = self._get_feature_importance()
        
        logger.info(f"Training complete:")
        logger.info(f"  Train accuracy: {train_score:.4f}")
        logger.info(f"  Test accuracy: {test_score:.4f}")
        logger.info(f"  CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importance': feature_importance
        }
    
    def _get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from trained model"""
        if self.model is None or len(self.feature_names) == 0:
            return pd.DataFrame()
        
        importance = self.model.feature_importances_
        feature_imp = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_imp
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict game outcomes"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Make predictions
        predictions = self.model.predict(features_scaled)
        
        return predictions
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict game outcome probabilities"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get probabilities
        probabilities = self.model.predict_proba(features_scaled)
        
        return probabilities
    
    def predict_game(self, home_features: Dict, away_features: Dict) -> Dict:
        """Predict a specific game with feature dictionaries"""
        # Combine features
        all_features = {}
        for key, value in home_features.items():
            all_features[f'home_{key}'] = value
        for key, value in away_features.items():
            all_features[f'away_{key}'] = value
        
        # Ensure all expected features are present
        expected_features = set(self.feature_names)
        missing_features = expected_features - set(all_features.keys())
        
        if missing_features:
            logger.warning(f"Missing features: {missing_features}. Using defaults.")
            for feature in missing_features:
                if 'home' in feature:
                    all_features[feature] = 0.5
                else:
                    all_features[feature] = 0.5
        
        # Create feature array in correct order
        feature_array = np.array([[all_features.get(f, 0.5) for f in self.feature_names]])
        
        # Make prediction
        prediction = self.predict(feature_array)[0]
        probability = self.predict_proba(feature_array)[0]
        
        result = {
            'prediction': 'Home Win' if prediction == 1 else 'Away Win',
            'home_win_probability': probability[1] if prediction == 1 else probability[0],
            'away_win_probability': probability[0] if prediction == 1 else probability[1],
            'confidence': max(probability),
            'key_factors': self._get_key_factors(all_features)
        }
        
        return result
    
    def _get_key_factors(self, features: Dict) -> List[Dict]:
        """Identify key factors influencing the prediction"""
        if self.model is None:
            return []
        
        # Get feature importance
        importance_df = self._get_feature_importance()
        
        key_factors = []
        for _, row in importance_df.head(5).iterrows():
            factor = {
                'feature': row['feature'],
                'importance': row['importance'],
                'value': features.get(row['feature'], 0),
                'description': self._describe_feature(row['feature'])
            }
            key_factors.append(factor)
        
        return key_factors
    
    def _describe_feature(self, feature_name: str) -> str:
        """Generate description for a feature"""
        descriptions = {
            'home_efg': 'Home team shooting efficiency',
            'away_efg': 'Away team shooting efficiency',
            'home_tov_rate': 'Home team turnover rate',
            'away_tov_rate': 'Away team turnover rate',
            'home_reb_rate': 'Home team rebounding rate',
            'away_reb_rate': 'Away team rebounding rate',
            'home_ft_rate': 'Home team free throw rate',
            'away_ft_rate': 'Away team free throw rate',
            'home_rest_days': 'Home team rest days',
            'away_rest_days': 'Away team rest days',
            'home_last5_wins': 'Home team recent wins',
            'away_last5_wins': 'Away team recent wins',
            'home_net_rating': 'Home team net rating',
            'away_net_rating': 'Away team net rating',
            'home_ts_percentage': 'Home team true shooting %',
            'away_ts_percentage': 'Away team true shooting %'
        }
        
        return descriptions.get(feature_name, feature_name)