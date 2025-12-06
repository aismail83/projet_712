"""
Script principal pour le projet IFT712
Classification des feuilles d'arbres
"""
import os 
import logging
import logging.config
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration du logging
from src.utils.config import LOGGING_CONFIG
logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger(__name__)

# Import des modules du projet
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.models.classifier_factory import ClassifierFactory
from src.evaluation.validator import ModelValidator
from src.evaluation.metrics import MetricsCalculator
import warnings
from sklearn.exceptions import UndefinedMetricWarning

# Filtrer ce warning spécifique
warnings.filterwarnings(
    "ignore",
    message="The number of unique classes is greater than 50% of the number of samples. `y` could represent a regression problem, not a classification problem.",
    category=UserWarning,
)

class LeafClassificationProject:
    """Classe principale pour le projet de classification des feuilles"""
    
    def __init__(self, data_path="src/data/raw"):
        """
        Initialise le projet
        
        Args:
            data_path (str): Chemin vers les données
        """
        self.data_path = Path(data_path)
        self.data_loader = DataLoader(data_path)
        self.preprocessor = DataPreprocessor()
        self.validator = ModelValidator(cv_folds=5, scoring='accuracy')
        self.metrics_calculator = None
        
        # Données
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_processed = None
        self.X_test_processed = None
        self.y_train_encoded = None
        self.y_test_encoded = None
        
        # Modèles
        self.models = {}
        self.results = {}
        
    def load_and_prepare_data(self):
        """Charge et prépare les données"""
        logger.info("=== CHARGEMENT DES DONNÉES ===")
        
        # Chargement des données
        train_data, test_data = self.data_loader.load_data()
        
        # Préparation des features et target
        X, y = self.data_loader.prepare_features_target()
        
        # Division des données
        self.X_train, self.X_test, self.y_train, self.y_test = self.data_loader.split_data(X, y)
        
        # Initialisation du préprocesseur
        numeric_features = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        self.preprocessor.create_preprocessing_pipeline(numeric_features)
        
        # Encodage des labels
        self.y_train_encoded = self.preprocessor.encode_labels(self.y_train)
        self.y_test_encoded = self.preprocessor.encode_labels(self.y_test)
        
        # Transformation des features
        self.preprocessor.fit_preprocessor(self.X_train)
        self.X_train_processed = self.preprocessor.transform_features(self.X_train)
        self.X_test_processed = self.preprocessor.transform_features(self.X_test)
        
        # Initialisation du calculateur de métriques
        self.metrics_calculator = MetricsCalculator(
            class_names=self.preprocessor.label_encoder.classes_
        )
        
        logger.info("Données préparées avec succès")
        logger.info(f"X_train shape: {self.X_train_processed.shape}")
        logger.info(f"X_test shape: {self.X_test_processed.shape}")
        
    def initialize_models(self):
        """Initialise les modèles à tester"""
        logger.info("=== INITIALISATION DES MODÈLES ===")

        model_configs = {
            # 'random_forest': {'n_estimators': 100},
            # 'svm': {'C': 1.0, 'kernel': 'rbf'},
            # 'knn': {'n_neighbors': 5},
            'logistic_regression': {'C': 1.0}#,
            # 'mlp': {'hidden_layer_sizes': (100,)},
            # 'naive_bayes': {'model_type': 'gaussian'},  # ✅ ajouté ici
        }

        for model_name, params in model_configs.items():
            self.models[model_name] = ClassifierFactory.create_classifier(model_name, **params)
            logger.info(f"Modèle {model_name} initialisé")

    
    def perform_hyperparameter_tuning(self):
        """
        Optimise les hyperparamètres pour plusieurs modèles en utilisant
        directement les estimateurs sklearn (sans wrappers), puis réinjecte
        les meilleurs modèles dans les wrappers existants.

        GridSearchCV est appliqué sur :
        - RandomForestClassifier
        - SVC
        - KNeighborsClassifier
        - LogisticRegression
        - MLPClassifier
        - XGBoostClassifier
        - NaiveBayes (GaussianNB / MultinomialNB)
        """
        logger.info("=== OPTIMISATION DES HYPERPARAMÈTRES (sklearn nus) ===")

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.naive_bayes import GaussianNB,MultinomialNB
        from xgboost import XGBClassifier

        X_train = self.X_train_processed
        y_train = self.y_train_encoded

        # 1️⃣ Grilles d’hyperparamètres
        param_grids = {
                "random_forest": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [10, 20, None],
                    "min_samples_split": [2, 5],
                },
                "svm": {
                    "C": [0.1, 1, 10],
                    "kernel": ["rbf", "linear"],
                    "gamma": ["scale", "auto"],
                },
                "knn": {
                    "n_neighbors": [3, 5, 7],
                    "weights": ["uniform", "distance"],
                },
                "logistic_regression": {
                    "C": [0.1, 1.0, 10.0],
                    "penalty": ["l2"],
                    "solver": ["lbfgs"],
                },
                "mlp": {
                    "hidden_layer_sizes": [(50,), (100,)],
                    "alpha": [0.0001, 0.001],
                    "learning_rate": ["constant", "adaptive"],
                },
                "naive_bayes": {
                    "var_smoothing": [1e-9, 1e-8, 1e-7],  # ✅ pour GaussianNB
                },
            }


        # 2️⃣ Base des estimateurs “nus”
        base_estimators = {
            "random_forest": RandomForestClassifier(random_state=42),
            "svm": SVC(probability=True, random_state=42),
            "knn": KNeighborsClassifier(),
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
            "mlp": MLPClassifier(max_iter=1000, random_state=42),
            "naive_bayes": GaussianNB(),  # ✅ pour données continues (Leaf Classification)
        }


        all_cv_results = []

        # 3️⃣ Boucle principale
        for model_name, base_estimator in base_estimators.items():
            if model_name not in self.models:
                continue

            logger.info(f"Optimisation des hyperparamètres pour {model_name} (GridSearchCV)")

            grid = param_grids[model_name]

            best_estimator, best_params, best_score, cv_results_df = self.validator.hyperparameter_tuning(
                base_estimator,
                grid,
                X_train,
                y_train,
                n_jobs=1,
            )

            # ✅ Sauvegarde des résultats CSV pour chaque modèle
            results_dir = Path("results/hyperparameter_tuning")
            results_dir.mkdir(parents=True, exist_ok=True)
            csv_path = results_dir / f"{model_name}_gridsearch.csv"
            cv_results_df.to_csv(csv_path, index=False)

            all_cv_results.append({
                "Modèle": model_name,
                "Meilleurs paramètres": best_params,
                "Score CV": best_score
            })

            logger.info(f"[{model_name}] Meilleur score CV: {best_score:.4f} avec paramètres: {best_params}")

            # Réinjection dans le wrapper
            wrapper = self.models[model_name]
            wrapper.model = best_estimator
            wrapper.params.update(best_params)

        # 🔹 Tableau récapitulatif de l’optimisation
        tuning_summary = pd.DataFrame(all_cv_results)
        logger.info("=== Résumé de l’optimisation ===")
        logger.info(f"\n{tuning_summary.to_string(index=False)}")

        # Sauvegarde du résumé global
        tuning_summary.to_csv("results/hyperparameter_tuning/summary.csv", index=False)

        logger.info("Optimisation des hyperparamètres terminée pour tous les modèles.")
        return tuning_summary

        
    def evaluate_models(self):
        """Évalue tous les modèles sur l'ensemble de test"""
        logger.info("=== ÉVALUATION DES MODÈLES ===")
        results_dir = Path("results/metrics")
        results_dir.mkdir(exist_ok=True)

        # Dossiers pour organisation
        reports_dir = results_dir / "classification_reports"
        predictions_dir = results_dir / "per_image_predictions"
        confusions_dir = results_dir / "confusions"

        reports_dir.mkdir(exist_ok=True)
        predictions_dir.mkdir(exist_ok=True)
        confusions_dir.mkdir(exist_ok=True)
        
        

        # S'assurer que le calculateur de métriques existe
        if self.metrics_calculator is None:
            # Adapter le nom de la classe si besoin
            from src.evaluation.metrics import MetricsCalculator  
            self.metrics_calculator = MetricsCalculator()

        # 🔁 On boucle maintenant sur self.models (les wrappers)
        for model_name, model in self.models.items():
            logger.info(f"Évaluation du modèle {model_name}")
            
            try:
                # ⚠️ Ici, on passe le wrapper à validator.evaluate_model
                metrics = self.validator.evaluate_model(
                    model,
                    self.X_train_processed,
                    self.X_test_processed,
                    self.y_train_encoded,
                    self.y_test_encoded
                )
                
                # Initialiser / mettre à jour l'entrée dans self.results
                if model_name in self.results:
                    self.results[model_name].update(metrics)
                else:
                    self.results[model_name] = dict(metrics)

                # 🔍 Prédictions brutes pour les métriques avancées
                y_pred = model.predict(self.X_test_processed)
                y_proba = (
                    
                    model.predict_proba(self.X_test_processed)
                    if hasattr(model, "predict_proba")
                    else None
                )

                # 🔢 Calcul des métriques détaillées (macro/micro, top-k, etc. selon ton implémentation)
                detailed_metrics = self.metrics_calculator.calculate_all_metrics(
                    self.y_test_encoded,
                    y_pred,
                    y_proba
                )
                self.results[model_name].update(detailed_metrics)

                # Rapport de classification lisible
                report = self.metrics_calculator.generate_classification_report(
                    self.y_test_encoded,
                    y_pred,
                    sort_by="f1-score",
                    ascending=True
                )
                # self.results[model_name]["classification_report"] = report



                report_path = reports_dir / f"{model_name}_classification_report.csv"

                report.to_csv(report_path, index=True)

                logger.info(f"Classification report saved to {report_path}")
              
                logger.info(
                    f"{model_name} - Accuracy test: {metrics['test_accuracy']:.4f}"
                )

                # Decoder labels pour obtenir nom de class
                true_labels = self.preprocessor.label_encoder.inverse_transform(self.y_test_encoded)
                pred_labels = self.preprocessor.label_encoder.inverse_transform(y_pred)

                # Confidence score (max de predict_proba)
                if y_proba is not None:
                    confidence = y_proba.max(axis=1)
                else:
                    confidence = [None] * len(y_pred)

                # Constuire dataframe
                predictions_df = pd.DataFrame({
                    "id": self.data_loader.ids_test.reset_index(drop=True),
                    "true_label": true_labels,
                    "pred_label": pred_labels,
                    "correct": (true_labels == pred_labels).astype(int),
                    "confidence": confidence
                })

                # Trie: pire → meilleur basé sur correctness et apres confidence
                predictions_df = predictions_df.sort_values(
                    by=["correct", "confidence"],
                    ascending=[True, True]
                )

                # Ajouter type d'erreur
                predictions_df["mistake_type"] = predictions_df.apply(
                    lambda row: f"{row['true_label']} → {row['pred_label']}"
                    if row["correct"] == 0 else "",
                    axis=1
                )

                # Sauvegarder CSV
                pred_path = predictions_dir / f"{model_name}_per_image_predictions.csv"
                predictions_df.to_csv(pred_path, index=False)
                logger.info(f"Per-image predictions saved to {pred_path}")

                # Sauvegarder predictions (déja triées)
                pred_path = results_dir / f"{model_name}_per_image_predictions.csv"
                predictions_df.to_csv(pred_path, index=False)

                # Construire résumé des confusions (vrai → predit)
                confusions = (
                    predictions_df[predictions_df["correct"] == 0]
                    .groupby(["true_label", "pred_label"])
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False)
                )

                confusion_path = confusions_dir / f"{model_name}_confusions.csv"
                confusions.to_csv(confusion_path, index=False)
                logger.info(f"Confusion table saved to {confusion_path}")

            except Exception as e:
                logger.error(f"Erreur lors de l'évaluation de {model_name}: {e}")

        
    def generate_comparison_report(self):
        """Génère un rapport de comparaison des modèles"""
        logger.info("=== RAPPORT DE COMPARAISON ===")
        
        # Créer un DataFrame avec les résultats
        results_list = []
        for model_name, result in self.results.items():
            if 'test_accuracy' in result:
                row = {
                    'Modèle': model_name,
                    'Accuracy (Test)': result['test_accuracy'],
                    'Precision (Test)': result['test_precision'],
                    'Recall (Test)': result['test_recall'],
                    'F1-Score (Test)': result['test_f1'],
                    'Accuracy (Train)': result['train_accuracy']
                }
                
                if 'best_cv_score' in result:
                    row['Score CV'] = result['best_cv_score']
                
                results_list.append(row)
        
        comparison_df = pd.DataFrame(results_list)
        comparison_df = comparison_df.sort_values('Accuracy (Test)', ascending=False)
        
        print("\n" + "="*80)
        print("COMPARAISON DES MODÈLES")
        print("="*80)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Visualisation des performances
        self._plot_model_comparison(comparison_df)
        
        return comparison_df
    
    def _plot_model_comparison(self, comparison_df):
        """Trace un graphique de comparaison des modèles"""
        plt.figure(figsize=(12, 8))
        
        models = comparison_df['Modèle']
        test_accuracy = comparison_df['Accuracy (Test)']
        train_accuracy = comparison_df['Accuracy (Train)']
        
        x = np.arange(len(models))
        width = 0.35
        
        plt.bar(x - width/2, train_accuracy, width, label='Train Accuracy', alpha=0.7)
        plt.bar(x + width/2, test_accuracy, width, label='Test Accuracy', alpha=0.7)
        
        plt.xlabel('Modèles')
        plt.ylabel('Accuracy')
        plt.title('Comparaison des Performances des Modèles')
        plt.xticks(x, models, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def run_complete_analysis(self):
        """Exécute l'analyse complète"""
        try:
            # Étape 1: Chargement et préparation des données
            self.load_and_prepare_data()
            
            # Étape 2: Initialisation des modèles
            self.initialize_models()
            
            # Étape 3: Optimisation des hyperparamètres
            cv_results_df=self.perform_hyperparameter_tuning()
            
            # Étape 4: Évaluation des modèles
            self.evaluate_models()
            
            # Étape 5: Génération du rapport
            comparison_df = self.generate_comparison_report()
            
            # Étape 6: Sauvegarde des résultats
            self.save_results(comparison_df)
            
            logger.info("Analyse complète terminée avec succès!")
            
            return comparison_df,cv_results_df
            
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse: {e}")
            raise
    
    def save_results(self, comparison_df):
        """Sauvegarde les résultats"""
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Sauvegarder le DataFrame de comparaison
        comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
        
        # Sauvegarder les résultats détaillés
        detailed_results = pd.DataFrame.from_dict(self.results, orient='index')
        detailed_results.to_csv(results_dir / "detailed_results.csv")
        
        logger.info(f"Résultats sauvegardés dans le répertoire {results_dir}")

def main():
    """Fonction principale"""
    print("=== PROJET IFT712 - CLASSIFICATION DES FEUILLES D'ARBRES ===")
    
    # Initialisation du projet
    project = LeafClassificationProject(data_path="data/raw")
    
    # Exécution de l'analyse complète
    results,cv_results_df = project.run_complete_analysis()
    print(cv_results_df)
    print("\n" + "="*80)
    print("ANALYSE TERMINÉE AVEC SUCCÈS!")
    print("="*80)
    
    # Afficher le meilleur modèle
    best_model = results.iloc[0]
    print(f"\nMEILLEUR MODÈLE: {best_model['Modèle']}")
    print(f"Accuracy sur le test set: {best_model['Accuracy (Test)']:.4f}")

if __name__ == "__main__":
    main()  