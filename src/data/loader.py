"""
Module pour le chargement et la préparation des données
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, RANDOM_STATE, TEST_SIZE

# Configuration du logging
logger = logging.getLogger(__name__)

class DataLoader:
    """Classe pour charger et préparer les données"""
    
    def __init__(self, data_path=None):
        """
        Initialise le chargeur de données
        
        Args:
            data_path (str): Chemin vers le répertoire des données
        """ 
        self.data_path = Path(data_path) if data_path else RAW_DATA_DIR
        self.train_data = None
        self.test_data = None
        self.features = None
        self.target = None
        self.ids = None
        self.ids_train = None
        self.ids_test = None
        
    def load_data(self, train_file="train.csv", test_file="test.csv"):
        """
        Charge les données d'entraînement et de test
        
        Args:
            train_file (str): Nom du fichier d'entraînement
            test_file (str): Nom du fichier de test
            
        Returns:
            tuple: (train_data, test_data) DataFrames pandas
        """
        try:
            train_path = self.data_path / train_file
            test_path = self.data_path / test_file
            
            logger.info(f"Chargement des données depuis {train_path}")
            self.train_data = pd.read_csv(train_path)
            
            if test_path.exists():
                self.test_data = pd.read_csv(test_path)
                logger.info(f"Données de test chargées depuis {test_path}")
            else:
                logger.warning(f"Fichier de test {test_path} non trouvé")
                
            logger.info(f"Shape des données d'entraînement: {self.train_data.shape}")
            if self.test_data is not None:
                logger.info(f"Shape des données de test: {self.test_data.shape}")
                
            return self.train_data, self.test_data
            
        except FileNotFoundError as e:
            logger.error(f"Erreur lors du chargement des données: {e}")
            raise
    def build_species_to_images_mapping(self):
        """
        Crée un dictionnaire mappant chaque espèce à la liste des IDs d'images
        (pour train + test si test a des labels).
        
        Returns:
            dict: {species_name: [id1, id2, ...]}
        """
        if self.train_data is None:
            raise ValueError("Les données doivent être chargées d'abord")

        mapping = self.train_data.groupby("species")["id"].apply(list).to_dict()

        if self.test_data is not None and "species" in self.test_data.columns:
            test_mapping = self.test_data.groupby("species")["id"].apply(list).to_dict()
            # Fusionner les deux dictionnaires
            for species, ids in test_mapping.items():
                if species in mapping:
                    mapping[species].extend(ids)
                else:
                    mapping[species] = ids

        self.species_to_images = mapping
        logger.info(f"Mapping espèces --> images créé pour {len(mapping)} classes")
        return mapping
    
    def prepare_features_target(self, target_column="species"):
        """
        Prépare les features et la target
        
        Args:
            target_column (str): Nom de la colonne cible
            
        Returns:
            tuple: (X, y) features et target
        """
        if self.train_data is None:
            raise ValueError("Les données doivent être chargées d'abord")
            
        # Vérifier si la colonne cible existe
        if target_column not in self.train_data.columns:
            raise ValueError(f"Colonne cible '{target_column}' non trouvée")
            
        # Séparer features et target et maintenir ids pour visualisation d'images mal classifiées
        self.target = self.train_data[target_column]
        self.ids = self.train_data["id"]
        self.features = self.train_data.drop(columns=[target_column, "id"])
        
        logger.info(f"Nombre de features: {len(self.features.columns)}")
        logger.info(f"Nombre de classes: {len(self.target.unique())}")
        
        return self.features, self.target
    
    def split_data(self, X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
        """
        Divise les données en ensembles d'entraînement, de test et conserve les IDs.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            test_size (float): Proportion pour le test set
            random_state (int): Seed pour la reproductibilité
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
            X, 
            y, 
            self.ids,
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )

        self.ids_train = ids_train.reset_index(drop=True)
        self.ids_test = ids_test.reset_index(drop=True)
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, X_train, X_test, y_train, y_test, filename="processed_data"):
        """
        Sauvegarde les données traitées
        
        Args:
            X_train, X_test, y_train, y_test: Données à sauvegarder
            filename (str): Nom de base pour les fichiers
        """
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarder les données
        X_train.to_csv(PROCESSED_DATA_DIR / f"{filename}_X_train.csv", index=False)
        X_test.to_csv(PROCESSED_DATA_DIR / f"{filename}_X_test.csv", index=False)
        y_train.to_csv(PROCESSED_DATA_DIR / f"{filename}_y_train.csv", index=False)
        y_test.to_csv(PROCESSED_DATA_DIR / f"{filename}_y_test.csv", index=False)
        
        logger.info(f"Données sauvegardées dans {PROCESSED_DATA_DIR}")