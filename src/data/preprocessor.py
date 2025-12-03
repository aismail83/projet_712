"""
Module pour le prétraitement des données
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Classe pour le prétraitement des données"""
    
    def __init__(self):
        """Initialise le préprocesseur"""
        self.preprocessor = None
        self.label_encoder = None
        self.feature_names = None
        
    def create_preprocessing_pipeline(self, numeric_features):
        """
        Crée le pipeline de prétraitement
        
        Args:
            numeric_features (list): Liste des features numériques
            
        Returns:
            ColumnTransformer: Pipeline de prétraitement
        """
        # Pipeline pour les features numériques
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Transformer pour toutes les colonnes numériques
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features)
            ]
        )
        
        self.feature_names = numeric_features
        logger.info(f"Pipeline créé avec {len(numeric_features)} features numériques")
        
        return self.preprocessor
    
    def fit_preprocessor(self, X):
        """
        Entraîne le préprocesseur
        
        Args:
            X (pd.DataFrame): Features à utiliser pour l'entraînement
        """
        if self.preprocessor is None:
            raise ValueError("Le pipeline doit être créé d'abord")
            
        logger.info("Entraînement du préprocesseur...")
        self.preprocessor.fit(X)
        logger.info("Préprocesseur entraîné")
    
    def transform_features(self, X):
        """
        Transforme les features
        
        Args:
            X (pd.DataFrame): Features à transformer
            
        Returns:
            np.array: Features transformées
        """
        if self.preprocessor is None:
            raise ValueError("Le préprocesseur doit être entraîné d'abord")
            
        X_transformed = self.preprocessor.transform(X)
        logger.info(f"Features transformées: shape {X_transformed.shape}")
        
        return X_transformed
    
    def encode_labels(self, y):
        """
        Encode les labels en valeurs numériques
        
        Args:
            y (pd.Series): Labels à encoder
            
        Returns:
            np.array: Labels encodés
        """
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        logger.info(f"Labels encodés: {len(self.label_encoder.classes_)} classes")
        return y_encoded
    
    def decode_labels(self, y_encoded):
        """
        Décode les labels numériques en labels originaux
        
        Args:
            y_encoded (np.array): Labels encodés
            
        Returns:
            np.array: Labels décodés
        """
        if self.label_encoder is None:
            raise ValueError("L'encodeur doit être entraîné d'abord")
            
        return self.label_encoder.inverse_transform(y_encoded)
    
    def get_feature_names(self):
        """Retourne les noms des features"""
        return self.feature_names