"""
Classe de base abstraite pour tous les classifieurs
"""
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, ClassifierMixin
import logging
import numpy as np

logger = logging.getLogger(__name__)

class BaseClassifier(ABC, BaseEstimator, ClassifierMixin):
    """Classe abstraite pour tous les classifieurs du projet"""
    
    def __init__(self, **kwargs):
        """
        Initialise le classifieur
        
        Args:
            **kwargs: Hyperparamètres du modèle
        """
        self.model = None
        self.is_fitted = False
        self.params = kwargs
        
    @abstractmethod
    def _create_model(self):
        """Crée l'instance du modèle (méthode abstraite)"""
        pass
        
    def fit(self, X, y):
        """
        Entraîne le modèle
        
        Args:
            X (array-like): Features d'entraînement
            y (array-like): Labels d'entraînement
            
        Returns:
            self: Instance entraînée
        """
        if self.model is None:
            self._create_model()
            
        logger.info(f"Entraînement du modèle {self.__class__.__name__}...")
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info("Modèle entraîné avec succès")
        
        return self
        
    def predict(self, X):
        """
        Prédit les labels pour les données X
        
        Args:
            X (array-like): Features pour la prédiction
            
        Returns:
            array: Prédictions
        """
        if not self.is_fitted:
            raise ValueError("Le modèle doit être entraîné avant de faire des prédictions")
            
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Prédit les probabilités pour les données X
        
        Args:
            X (array-like): Features pour la prédiction
            
        Returns:
            array: Probabilités des classes
        """
        if not self.is_fitted:
            raise ValueError("Le modèle doit être entraîné avant de faire des prédictions")
            
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise NotImplementedError("Ce modèle ne supporte pas predict_proba")
    
    def get_params(self, deep=True):
        """
        Retourne les paramètres du modèle
        
        Args:
            deep (bool): Si True, retourne les paramètres de manière récursive
            
        Returns:
            dict: Paramètres du modèle
        """
        return self.params
    
    def set_params(self, **params):
        """
        Définit les paramètres du modèle
        
        Args:
            **params: Nouveaux paramètres
            
        Returns:
            self: Instance avec nouveaux paramètres
        """
        self.params.update(params)
        if self.model is not None:
            self.model.set_params(**params)
        return self
    
    def score(self, X, y):
        """
        Retourne le score de précision
        
        Args:
            X (array-like): Features de test
            y (array-like): Labels de test
            
        Returns:
            float: Score de précision
        """
        from sklearn.metrics import accuracy_score
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)