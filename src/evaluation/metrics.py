"""
Module pour le calcul et la visualisation des métriques
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report, 
                           roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import label_binarize
import logging
import os

logger = logging.getLogger(__name__)

class MetricsCalculator:
    """Classe pour calculer et visualiser les métriques de performance"""
    
    
    def __init__(self, class_names=None, output_dir="results/metrics"):
        """
        Initialise le calculateur de métriques
        
        Args:
            class_names (list): Noms des classes
            output_dir (str): Répertoire pour sauvegarder les plots et rapports
        """
        self.class_names = class_names
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def calculate_all_metrics(self, y_true, y_pred, y_proba=None):
        """
        Calcule toutes les métriques de classification
        
        Args:
            y_true (array): Labels réels
            y_pred (array): Labels prédits
            y_proba (array): Probabilités des classes
            
        Returns:
            dict: Dictionnaire des métriques
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Métriques par classe si moins de 20 classes
        if len(np.unique(y_true)) <= 20:
            metrics['precision_per_class'] = precision_score(y_true, y_pred, average=None, zero_division=0)
            metrics['recall_per_class'] = recall_score(y_true, y_pred, average=None, zero_division=0)
            metrics['f1_per_class'] = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, figsize=(12, 10), save = False):
        """
        Trace la matrice de confusion
        
        Args:
            y_true (array): Labels réels
            y_pred (array): Labels prédits
            model_name (str): Nom du modèle
            figsize (tuple): Taille de la figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        
        plt.title(f'Matrice de Confusion - {model_name}')
        plt.ylabel('Vraies étiquettes')
        plt.xlabel('Étiquettes prédites')
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, f"{model_name}_confusion_matrix.png")
            plt.savefig(path)
            logger.info(f"Matrice de confusion sauvegardée: {path}")
        
        plt.show()
        plt.close()

        
        return cm
    
    def plot_roc_curves(self, y_true, y_proba, model_name, figsize=(10, 8)):
        """
        Trace les courbes ROC pour la classification multi-classes
        
        Args:
            y_true (array): Labels réels
            y_proba (array): Probabilités des classes
            model_name (str): Nom du modèle
            figsize (tuple): Taille de la figure
        """
        n_classes = y_proba.shape[1]
        
        # Binariser les labels pour la courbe ROC
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        # Calcul des courbes ROC pour chaque classe
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Courbe ROC micro-average
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_proba.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        plt.figure(figsize=figsize)
        
        # Tracer la courbe ROC micro-average
        plt.plot(fpr["micro"], tpr["micro"],
                label=f'ROC curve micro-average (AUC = {roc_auc["micro"]:.2f})',
                color='deeppink', linestyle=':', linewidth=4)
        
        # Tracer les courbes ROC pour chaque classe (max 10 classes pour la lisibilité)
        colors = plt.cm.rainbow(np.linspace(0, 1, min(n_classes, 10)))
        for i, color in zip(range(min(n_classes, 10)), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'ROC curve class {i} (AUC = {roc_auc[i]:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taux de Faux Positifs')
        plt.ylabel('Taux de Vrais Positifs')
        plt.title(f'Courbes ROC - {model_name}')
        plt.legend(loc="lower right")
        plt.show()
        
        return roc_auc
    
    def generate_classification_report(self, y_true, y_pred, sort_by="f1-score", ascending=True):
        """
        Génère un rapport de classification détaillé et ordonné.

        Args:
            y_true (array): Vérités terrain
            y_pred (array): Prédictions
            sort_by (str): "precision", "recall", "f1-score" ou "support"
            ascending (bool): True = du pire au meilleur (par défaut)
        
        Returns:
            pd.DataFrame: Rapport de classification ordonné
        """

        # Request the output as a dictionary
        report_dict = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            zero_division=0,
            output_dict=True
        )

        # Df
        df = pd.DataFrame(report_dict).transpose()

        
        per_class_df = df[~df.index.isin(["accuracy", "macro avg", "weighted avg"])]

        # Trie
        per_class_df = per_class_df.sort_values(by=sort_by, ascending=ascending)

        return per_class_df
    
    def plot_feature_importance(self, model, feature_names, top_n=20, figsize=(10, 8)):
        """
        Trace l'importance des features pour les modèles qui le supportent
        
        Args:
            model: Modèle entraîné
            feature_names (list): Noms des features
            top_n (int): Nombre de features à afficher
            figsize (tuple): Taille de la figure
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            
            # Trier les features par importance
            indices = np.argsort(importances)[::-1]
            
            # Prendre les top_n features
            indices = indices[:top_n]
            
            plt.figure(figsize=figsize)
            plt.title("Importance des Features")
            plt.bar(range(len(indices)), importances[indices])
            plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
            plt.tight_layout()
            plt.show()
        else:
            logger.warning("Ce modèle ne supporte pas feature_importances_")