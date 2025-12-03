"""
Module pour la validation croisée et l'optimisation des hyperparamètres
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging
import pandas as pd
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class ModelValidator:
    """Classe pour la validation et l'optimisation des modèles"""
    
    def __init__(self, cv_folds=5, scoring='accuracy', random_state=42):
        """
        Initialise le validateur
        
        Args:
            cv_folds (int): Nombre de folds pour la validation croisée
            scoring (str): Métrique pour l'évaluation
            random_state (int): Seed pour la reproductibilité
        """
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.cv_results = {}
        
    def perform_cross_validation(self, model, X, y, cv_folds=None):
        """
        Effectue une validation croisée
        
        Args:
            model: Modèle à évaluer
            X (array-like): Features
            y (array-like): Labels
            cv_folds (int): Nombre de folds (optionnel)
            
        Returns:
            dict: Résultats de la validation croisée
        """
        if cv_folds is None:
            cv_folds = self.cv_folds
            
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        logger.info(f"Validation croisée {cv_folds}-fold pour {model.__class__.__name__}")
        
        # Scores de validation croisée
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=self.scoring, n_jobs=-1)
        
        results = {
            'mean_score': np.mean(cv_scores),
            'std_score': np.std(cv_scores),
            'cv_scores': cv_scores,
            'model_name': model.__class__.__name__
        }
        
        logger.info(f"Score CV: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        
        return results
    
    def hyperparameter_tuning(self, model, param_grid, X, y, cv_folds=None, n_jobs=-1):
        """
        Optimise les hyperparamètres avec GridSearch
        
        Args:
            model: Modèle à optimiser
            param_grid (dict): Grille des hyperparamètres
            X (array-like): Features
            y (array-like): Labels
            cv_folds (int): Nombre de folds
            n_jobs (int): Nombre de jobs parallèles
            
        Returns:
            tuple: (best_model, best_params, best_score)
        """
        if cv_folds is None:
            cv_folds = self.cv_folds
            
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring=self.scoring,
            n_jobs=n_jobs,
            verbose=1,
            return_train_score=True
        )
        
        logger.info(f"Recherche d'hyperparamètres pour {model.__class__.__name__}")
        logger.info(f"Grille: {param_grid}")
        
        grid_search.fit(X, y)
        # 🔹 Conversion des résultats complets en DataFrame
        cv_results_df = pd.DataFrame(grid_search.cv_results_)
        logger.info(f"Meilleurs paramètres: {grid_search.best_params_}")
        logger.info(f"Meilleur score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_,cv_results_df
    
    def evaluate_model(self, model, X_train, X_test, y_train, y_test):
        """
        Évalue un modèle sur les ensembles d'entraînement et de test
        
        Args:
            model: Modèle à évaluer
            X_train, X_test: Features d'entraînement et de test
            y_train, y_test: Labels d'entraînement et de test
            
        Returns:
            dict: Métriques d'évaluation
        """
        # Entraînement du modèle
        model.fit(X_train, y_train)
        
        # Prédictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calcul des métriques
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'test_accuracy': accuracy_score(y_test, y_test_pred),
            'train_precision': precision_score(y_train, y_train_pred, average='weighted', zero_division=0),
            'test_precision': precision_score(y_test, y_test_pred, average='weighted', zero_division=0),
            'train_recall': recall_score(y_train, y_train_pred, average='weighted', zero_division=0),
            'test_recall': recall_score(y_test, y_test_pred, average='weighted', zero_division=0),
            'train_f1': f1_score(y_train, y_train_pred, average='weighted', zero_division=0),
            'test_f1': f1_score(y_test, y_test_pred, average='weighted', zero_division=0),
            'model_name': model.__class__.__name__
        }
        
        logger.info(f"Accuracy - Train: {metrics['train_accuracy']:.4f}, Test: {metrics['test_accuracy']:.4f}")
        
        return metrics
    
    def compare_models(self, models: Dict[str, Any], X, y) -> pd.DataFrame:
        """
        Compare plusieurs modèles avec validation croisée
        
        Args:
            models (dict): Dictionnaire de modèles {nom: modèle}
            X (array-like): Features
            y (array-like): Labels
            
        Returns:
            pd.DataFrame: Résultats de comparaison
        """
        results = []
        
        for name, model in models.items():
            logger.info(f"Évaluation du modèle: {name}")
            
            # Validation croisée
            cv_results = self.perform_cross_validation(model, X, y)
            
            result = {
                'model': name,
                'mean_cv_score': cv_results['mean_score'],
                'std_cv_score': cv_results['std_score'],
                'min_cv_score': np.min(cv_results['cv_scores']),
                'max_cv_score': np.max(cv_results['cv_scores'])
            }
            
            results.append(result)
        
        # Créer un DataFrame avec les résultats
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('mean_cv_score', ascending=False)
        
        logger.info("Comparaison des modèles terminée")
        return results_df