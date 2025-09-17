# app.py

import json
import ollama
import numpy as np
import os
import glob
import pickle
import time
import logging
from tqdm import tqdm
from typing import List, Dict, Any, Optional

# --- Configuration & Constants (Improvement 5 & Minor Suggestion) ---
DATA_DIRECTORY = 'trainingData'
CACHE_FILE = 'embedding_cache.pkl'
MODEL_NAME = 'embeddinggemma:300m'
SIMILARITY_THRESHOLD = 0.25 # Don't classify if confidence is below this

# --- Setup Logging (Improvement 6) ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculates the cosine similarity between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

class MoneyFlowClassifier:
    """
    A classifier that uses pre-generated, cached embeddings to categorize
    financial statements based on semantic similarity.
    """
    def __init__(self, model_name: str, data_directory: str, cache_file: str, similarity_threshold: float):
        self.model_name = model_name
        self.data_directory = data_directory
        self.cache_file = cache_file
        self.similarity_threshold = similarity_threshold
        self.examples: List[Dict[str, str]] = []
        self.example_embeddings: np.ndarray = np.array([])
        logger.info(f"Initializing classifier with model: {self.model_name}")

    def _get_source_files_metadata(self) -> Dict[str, float]:
        """Finds all JSON files in the data directory and returns their metadata."""
        search_pattern = os.path.join(self.data_directory, '*.json')
        source_files = sorted(glob.glob(search_pattern))
        return {f: os.path.getmtime(f) for f in source_files}

    def _validate_example(self, example: Any, filename: str) -> bool:
        """Validates the structure of a single example entry. (Improvement 8)"""
        if not isinstance(example, dict):
            logger.warning(f"Skipping non-dictionary item in {filename}.")
            return False
        required_keys = ['statement', 'money_flow']
        if not all(key in example for key in required_keys):
            logger.warning(f"Skipping malformed item in {filename}: missing keys. Found: {example.keys()}")
            return False
        return True

    def _generate_and_cache_embeddings(self, files_metadata: Dict[str, float]):
        """Loads data, generates embeddings, and saves them to a cache file."""
        logger.info("-> Generating new embeddings cache...")
        start_time = time.time()

        # Load and validate data from all found files
        all_examples = []
        for filename in files_metadata.keys():
            try:
                with open(filename, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        # Validate each example before adding
                        for item in data:
                            if self._validate_example(item, filename):
                                all_examples.append(item)
                    else:
                        logger.warning(f"Data in {filename} is not a list and will be skipped.")
            except json.JSONDecodeError:
                logger.warning(f"Could not decode JSON from {filename}. File will be skipped.")
            except Exception as e:
                logger.error(f"An error occurred while reading {filename}: {e}")

        if not all_examples:
            logger.error("No valid examples loaded. The classifier cannot be trained.")
            return

        self.examples = all_examples
        statements = [item['statement'] for item in self.examples]
        logger.info(f"Loaded a total of {len(self.examples)} valid examples.")

        try:
            responses = []
            # Improvement 2: Acknowledging batch processing. While ollama-python iterates,
            # this structure is where a true batch call would go with other APIs.
            for stmt in tqdm(statements, desc="   Generating Embeddings"):
                response = ollama.embeddings(model=self.model_name, prompt=stmt)
                responses.append(response)

            self.example_embeddings = np.array([res['embedding'] for res in responses])

            # Improvement 3: For extremely large datasets, this is where one might
            # implement memory-mapped files (np.memmap) instead of saving directly.
            cache_data = {
                'metadata': files_metadata,
                'embeddings': self.example_embeddings,
                'examples': self.examples
            }

            with open(self.cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            
            end_time = time.time()
            logger.info(f"-> Cache created successfully. Saved to '{self.cache_file}'. (Took {end_time - start_time:.2f} seconds)")

        except Exception as e:
            logger.critical(f"A critical error occurred during embedding generation: {e}")
            logger.critical("Please ensure Ollama is running and the model is available.")
            exit()

    def setup(self):
        """Prepares the classifier by loading from cache or regenerating if necessary."""
        current_files_metadata = self._get_source_files_metadata()

        if not current_files_metadata:
            logger.error(f"No JSON files found in the '{self.data_directory}' directory.")
            exit()
        
        logger.info(f"Found {len(current_files_metadata)} source file(s) in '{self.data_directory}'")

        if os.path.exists(self.cache_file):
            logger.info(f"Found cache file: '{self.cache_file}'. Validating...")
            try:
                with open(self.cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                
                if cache_data.get('metadata') == current_files_metadata:
                    logger.info("-> Cache is valid. Loading embeddings from disk.")
                    self.example_embeddings = cache_data['embeddings']
                    self.examples = cache_data['examples']
                    return
                else:
                    logger.warning("-> Cache is stale (source files have changed). Regenerating.")
            except (pickle.UnpicklingError, EOFError):
                 logger.warning("-> Cache file is corrupted. Regenerating.")

        self._generate_and_cache_embeddings(current_files_metadata)
    
    def predict(self, new_statement: str) -> Optional[Dict[str, Any]]:
        """
        Predicts the money_flow for a new statement. (Improvements 4 & 7)
        Returns a dictionary with the prediction and confidence score, or None on error.
        """
        # --- Input Validation (Improvement 4) ---
        if not new_statement or not isinstance(new_statement, str) or not new_statement.strip():
            logger.error("Invalid input: Statement must be a non-empty string.")
            return None

        if self.example_embeddings.size == 0:
            logger.error("Classifier is not ready. No embeddings loaded.")
            return None

        logger.info(f"Analyzing statement: '{new_statement}'")

        try:
            new_embedding = np.array(ollama.embeddings(
                model=self.model_name,
                prompt=new_statement
            )['embedding'])
        except Exception as e:
            logger.error(f"Failed to generate embedding for new statement: {e}")
            return None

        similarities = np.array([cosine_similarity(new_embedding, emb) for emb in self.example_embeddings])
        best_match_index = np.argmax(similarities)
        best_similarity = similarities[best_match_index]

        # --- Use Similarity Threshold (Improvement 5) ---
        if best_similarity < self.similarity_threshold:
            prediction = 'unknown'
            logger.warning(f"Confidence ({best_similarity:.4f}) is below threshold ({self.similarity_threshold}).")
        else:
            prediction = self.examples[best_match_index]['money_flow']

        # --- Return Detailed Dictionary (Improvement 7) ---
        result = {
            'prediction': prediction,
            'confidence': float(best_similarity),
            'most_similar_example': self.examples[best_match_index]['statement']
        }
        return result

# --- Main part of the script ---
if __name__ == "__main__":
    classifier = MoneyFlowClassifier(
        model_name=MODEL_NAME,
        data_directory=DATA_DIRECTORY,
        cache_file=CACHE_FILE,
        similarity_threshold=SIMILARITY_THRESHOLD
    )
    classifier.setup()

    # --- Test Statements (Syntax Error Fixed - Improvement 1) ---
    test_statements = [
        "Withdrew cash for office supplies",
        "Received a cash grant from a foundation",
        "Customer paid their outstanding invoice in cash",
        "Bought a new company car with cash", # Comma added
        "Imma buy a new Car and sell my old ass Bike" # Edge case: empty string
    ]
    
    if classifier.examples:
        for statement in test_statements:
            result = classifier.predict(statement)
            print("-" * 60)
            if result:
                logger.info(f"Statement: '{statement}'")
                logger.info(
                    f"--> Prediction: '{result['prediction'].upper()}' "
                    f"| Confidence: {result['confidence']:.2%}"
                )
                logger.info(f"    (Most similar to: '{result['most_similar_example']}')")
            else:
                logger.error(f"Could not get a prediction for statement: '{statement}'")
        print("-" * 60)