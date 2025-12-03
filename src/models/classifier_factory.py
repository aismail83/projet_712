"""
Factory pour créer les différents classifieurs
"""
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from xgboost import XGBClassifier
import logging
from src.models.base_classifier import BaseClassifier

logger = logging.getLogger(__name__)


class RandomForestWrapper(BaseClassifier):
    """Wrapper pour Random Forest"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = RandomForestClassifier(random_state=42, **params)

    def get_default_params(self):
        return {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1}


class SVMWrapper(BaseClassifier):
    """Wrapper pour SVM"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = SVC(probability=True, random_state=42, **params)

    def get_default_params(self):
        return {'C': 1.0, 'kernel': 'rbf', 'gamma': 'scale'}


class GradientBoostingWrapper(BaseClassifier):
    """Wrapper pour Gradient Boosting"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = GradientBoostingClassifier(random_state=42, **params)

    def get_default_params(self):
        return {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3}


class KNNWrapper(BaseClassifier):
    """Wrapper pour K-Nearest Neighbors"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = KNeighborsClassifier(**params)

    def get_default_params(self):
        return {'n_neighbors': 5, 'weights': 'uniform', 'algorithm': 'auto'}


class LogisticRegressionWrapper(BaseClassifier):
    """Wrapper pour Logistic Regression"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = LogisticRegression(random_state=42, max_iter=1000, **params)

    def get_default_params(self):
        return {'C': 1.0, 'penalty': 'l2', 'solver': 'lbfgs', 'multi_class': 'auto'}


class MLPWrapper(BaseClassifier):
    """Wrapper pour Multi-Layer Perceptron"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = MLPClassifier(random_state=42, **params)

    def get_default_params(self):
        return {'hidden_layer_sizes': (100,), 'activation': 'relu', 'solver': 'adam',
                'alpha': 0.0001, 'learning_rate': 'constant', 'max_iter': 1000}


class XGBoostWrapper(BaseClassifier):
    """Wrapper pour XGBoost"""
    def _create_model(self):
        params = self.params.copy()
        params.pop("random_state", None)
        self.model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss', **params)

    def get_default_params(self):
        return {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8}


class NaiveBayesWrapper(BaseClassifier):
    """Wrapper pour Naïve Bayes"""
    def _create_model(self):
        params = self.params.copy()
        model_type = params.pop('model_type', 'gaussian')

        if model_type == 'multinomial':
            self.model = MultinomialNB(**params)
        else:
            self.model = GaussianNB(**params)

    def get_default_params(self):
        return {
            'model_type': 'gaussian',  # ou 'multinomial'
            'var_smoothing': 1e-9,     # paramètre de GaussianNB
        }


class ClassifierFactory:
    """Factory pour créer des classifieurs"""
    @staticmethod
    def create_classifier(classifier_type, **params):
        classifiers = {
            'random_forest': RandomForestWrapper,
            'svm': SVMWrapper,
            'gradient_boosting': GradientBoostingWrapper,
            'knn': KNNWrapper,
            'logistic_regression': LogisticRegressionWrapper,
            'mlp': MLPWrapper,
            'xgboost': XGBoostWrapper,
            'naive_bayes': NaiveBayesWrapper,  # ✅ ajouté ici
        }

        if classifier_type not in classifiers:
            raise ValueError(f"Classifieur non supporté: {classifier_type}")

        return classifiers[classifier_type](**params)

    @staticmethod
    def get_all_classifiers():
        """Retourne tous les classifieurs disponibles avec leurs paramètres par défaut"""
        return {
            'random_forest': RandomForestWrapper().get_default_params(),
            'svm': SVMWrapper().get_default_params(),
            'gradient_boosting': GradientBoostingWrapper().get_default_params(),
            'knn': KNNWrapper().get_default_params(),
            'logistic_regression': LogisticRegressionWrapper().get_default_params(),
            'mlp': MLPWrapper().get_default_params(),
            'xgboost': XGBoostWrapper().get_default_params(),
            'naive_bayes': NaiveBayesWrapper().get_default_params(),  # ✅ ajouté ici aussi
        }
