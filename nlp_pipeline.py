"""
Language Detector using Character N-grams.

This module implements a language identification system using character n-grams
with scikit-learn. It supports training on custom datasets, evaluating model 
performance, and predicting languages for new text inputs.

The approach uses character n-grams (typically 2-4 grams) which capture 
distinctive patterns of different languages (e.g., common letter combinations,
diacritics, etc.) combined with a Multinomial Naive Bayes classifier.

Requirements:
    - scikit-learn
    - nltk
    - numpy

Usage:
    Training with sample data:
        python main.py --generate-sample --evaluate
    
    Training with custom data:
        python main.py --train data/train.json --test data/test.json --output output/
    
    Prediction:
        python main.py --predict "Hello world" --model output/language_detector.pkl
"""

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Configure logging before other imports
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Third-party imports
try:
    import nltk
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError as e:
    logger.error(f"Missing required dependency: {e}")
    logger.error("Please install requirements: pip install scikit-learn nltk numpy")
    sys.exit(1)

# Download required NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    logger.info("Downloading required NLTK data...")
    nltk.download('punkt', quiet=True)


class TextPreprocessor:
    """
    Handles text preprocessing and normalization for language detection.
    
    Character n-grams are generally robust to minor variations, but normalization
    helps improve consistency across different text sources.
    """
    
    def __init__(self, lowercase: bool = True, normalize_whitespace: bool = True):
        """
        Initialize the text preprocessor.
        
        Args:
            lowercase: Whether to convert text to lowercase
            normalize_whitespace: Whether to normalize whitespace characters
        """
        self.lowercase = lowercase
        self.normalize_whitespace = normalize_whitespace
    
    def preprocess(self, text: str) -> str:
        """
        Preprocess input text for language detection.
        
        Args:
            text: Raw input text string
            
        Returns:
            Preprocessed text string
            
        Raises:
            TypeError: If input is not a string
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string input, got {type(text)}")
        
        # Handle empty strings
        if not text.strip():
            return ""
        
        # Convert to lowercase if specified
        if self.lowercase:
            text = text.lower()
        
        # Normalize whitespace: replace multiple spaces/newlines with single space
        if self.normalize_whitespace:
            text = ' '.join(text.split())
        
        return text


class NGramLanguageDetector:
    """
    Language detector using character n-grams and Multinomial Naive Bayes.
    
    This class implements a statistical approach to language identification
    by analyzing character-level patterns (n-grams) that are distinctive
    to different languages.
    """
    
    def __init__(self, ngram_range: Tuple[int, int] = (2, 4), 
                 min_df: int = 1, max_df: float = 1.0):
        """
        Initialize the language detector.
        
        Args:
            ngram_range: Tuple of (min_n, max_n) for character n-grams (default: 2-4)
            min_df: Minimum document frequency for features (default: 1)
            max_df: Maximum document frequency for features (default: 1.0)
        """
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.model: Optional[Pipeline] = None
        self.preprocessor = TextPreprocessor()
        self.is_fitted = False
        self.classes_: Optional[List[str]] = None
        
    def _build_pipeline(self) -> Pipeline:
        """
        Construct the sklearn pipeline with vectorizer and classifier.
        
        Returns:
            Configured sklearn Pipeline object
        """
        # Character n-gram vectorizer: converts text to n-gram frequency vectors
        vectorizer = CountVectorizer(
            analyzer='char',  # Character-level analysis
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=True  # Apply sublinear tf scaling (1 + log(tf))
        )
        
        # Multinomial Naive Bayes is well-suited for text classification
        # with discrete features (word counts, character counts)
        classifier = MultinomialNB(alpha=0.1)  # Smoothing parameter
        
        return Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', classifier)
        ])
    
    def train(self, texts: List[str], labels: List[str]) -> None:
        """
        Train the language detector on provided data.
        
        Args:
            texts: List of training text samples
            labels: List of corresponding language codes (e.g., 'en', 'fr', 'de')
            
        Raises:
            ValueError: If input data is invalid or empty
            RuntimeError: If training fails
        """
        if not texts or not labels:
            raise ValueError("Training texts and labels cannot be empty")
        
        if len(texts) != len(labels):
            raise ValueError(
                f"Mismatch between texts ({len(texts)}) and labels ({len(labels)})"
            )
        
        logger.info(f"Training language detector on {len(texts)} samples...")
        logger.info(f"N-gram range: {self.ngram_range}")
        
        try:
            # Preprocess all texts
            processed_texts = [
                self.preprocessor.preprocess(text) for text in texts
            ]
            
            # Build and train the model
            self.model = self._build_pipeline()
            self.model.fit(processed_texts, labels)
            
            # Store classes for reference
            self.classes_ = self.model.classes_.tolist()
            self.is_fitted = True
            
            logger.info(f"Training completed. Detected languages: {self.classes_}")
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise RuntimeError(f"Training failed: {e}")
    
    def predict(self, texts: Union[str, List[str]]) -> List[str]:
        """
        Predict the language for given text(s).
        
        Args:
            texts: Single text string or list of text strings
            
        Returns:
            List of predicted language codes
            
        Raises:
            RuntimeError: If model has not been trained
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be trained before prediction")
        
        # Handle single string input
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            # Preprocess input texts
            processed_texts = [
                self.preprocessor.preprocess(text) for text in texts
            ]
            
            # Make predictions
            predictions = self.model.predict(processed_texts)
            return predictions.tolist()
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise
    
    def predict_proba(self, texts: Union[str, List[str]]) -> List[Dict[str, float]]:
        """
        Predict language probabilities for given text(s).
        
        Returns probability distributions over all trained languages.
        
        Args:
            texts: Single text string or list of text strings
            
        Returns:
            List of dictionaries mapping language codes to probabilities
            
        Raises:
            RuntimeError: If model has not been trained
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be trained before prediction")
        
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            processed_texts = [
                self.preprocessor.preprocess(text) for text in texts
            ]
            
            # Get probability distributions
            probabilities = self.model.predict_proba(processed_texts)
            classes = self.model.classes_
            
            # Convert to list of dictionaries
            results = []
            for prob_dist in probabilities:
                prob_dict = {
                    cls: float(prob) 
                    for cls, prob in zip(classes, prob_dist)
                }
                results.append(prob_dict)
            
            return results
            
        except Exception as e:
            logger.error(f"Error during probability calculation: {e}")
            raise
    
    def evaluate(self, texts: List[str], labels: List[str]) -> Dict:
        """
        Evaluate model performance on test data.
        
        Calculates accuracy, precision, recall, F1-score, and confusion matrix.
        
        Args:
            texts: List of test text samples
            labels: True language labels for test samples
            
        Returns:
            Dictionary containing evaluation metrics and reports
            
        Raises:
            RuntimeError: If model has not been trained
            ValueError: If input data is invalid
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before evaluation")
        
        if len(texts) != len(labels):
            raise ValueError("Number of texts and labels must match")
        
        try:
            predictions = self.predict(texts)
            
            # Generate detailed classification report
            report = classification_report(
                labels, 
                predictions, 
                output_dict=True,
                zero_division=0
            )
            
            # Generate confusion matrix
            cm = confusion_matrix(labels, predictions)
            
            # Extract unique labels for matrix indexing
            unique_labels = sorted(set(labels) | set(predictions))
            
            return {
                'classification_report': report,
                'confusion_matrix': {
                    'matrix': cm.tolist(),
                    'labels': unique_labels
                },
                'accuracy': float(report['accuracy']),
                'macro_avg': report['macro avg'],
                'weighted_avg': report['weighted avg'],
                'support': len(texts)
            }
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            raise
    
    def save(self, filepath: Union[str, Path]) -> None:
        """
        Save trained model to disk using pickle.
        
        Args:
            filepath: Path where model should be saved
            
        Raises:
            RuntimeError: If model has not been trained
            IOError: If file cannot be written
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted model")
        
        filepath = Path(filepath)
        
        try:
            # Create parent directory if it doesn't exist
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Save model state
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'ngram_range': self.ngram_range,
                    'min_df': self.min_df,
                    'max_df': self.max_df,
                    'classes': self.classes_,
                    'preprocessor_params': {
                        'lowercase': self.preprocessor.lowercase,
                        'normalize_whitespace': self.preprocessor.normalize_whitespace
                    }
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
                
            logger.info(f"Model saved successfully to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise IOError(f"Failed to save model: {e}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'NGramLanguageDetector':
        """
        Load trained model from disk.
        
        Args:
            filepath: Path to saved model file
            
        Returns:
            Loaded NGramLanguageDetector instance
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            IOError: If file cannot be read or is corrupted
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            # Reconstruct instance
            instance = cls(
                ngram_range=data['ngram_range'],
                min_df=data['min_df'],
                max_df=data['max_df']
            )
            
            instance.model = data['model']
            instance.classes_ = data.get('classes', [])
            instance.preprocessor = TextPreprocessor(
                **data['preprocessor_params']
            )
            instance.is_fitted = True
            
            logger.info(f"Model loaded successfully from {filepath}")
            return instance
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise IOError(f"Failed to load model: {e}")


def ensure_output_dir(output_dir: str = "output") -> Path:
    """
    Ensure output directory exists, creating it if necessary.
    
    Args:
        output_dir: Relative path to output directory
        
    Returns:
        Path object representing the output directory
        
    Raises:
        OSError: If directory cannot be created
    """
    try:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    except Exception as e:
        logger.error(f"Failed to create output directory: {e}")
        raise


def generate_sample_data() -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Generate sample training and test data for demonstration.
    
    Creates synthetic multilingual dataset with English, French, German, 
    Spanish, and Italian text samples.
    
    Returns:
        Tuple of (train_texts, train_labels, test_texts, test_labels)
    """
    samples = {
        'en': [
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning is a subset of artificial intelligence.",
            "Python is a high-level programming language widely used in data science.",
            "Natural language processing enables computers to understand human language.",
            "The weather is beautiful today and the sun is shining brightly."
        ],
        'fr': [
            "Le renard brun rapide saute par-dessus le chien paresseux.",
            "L'apprentissage automatique est un sous-ensemble de l'intelligence artificielle.",
            "Python est un langage de programmation de haut niveau largement utilisé.",
            "Le traitement du langage naturel permet aux ordinateurs de comprendre le texte.",
            "Le temps est magnifique aujourd'hui et le soleil brille intensément."
        ],
        'de': [
            "Der schnelle braune Fuchs springt über den faulen Hund.",
            "Maschinelles Lernen ist eine Teilmenge der künstlichen Intelligenz.",
            "Python ist eine weit verbreitete Hochsprache für Data Science.",
            "Die Verarbeitung natürlicher Sprache ermöglicht das Textverständnis.",
            "Das Wetter ist heute wunderschön und die Sonne scheint hell."
        ],
        'es': [
            "El rápido zorro marrón salta sobre el perro perezoso.",
            "El aprendizaje automático es un subconjunto de la inteligencia artificial.",
            "Python es un lenguaje de programación de alto nivel muy utilizado.",
            "El procesamiento del lenguaje natural permite comprender texto.",
            "El clima está hermoso hoy y el sol brilla intensamente."
        ],
        'it': [
            "La volpe marrone veloce salta sopra il cane pigro.",
            "L'apprendimento automatico è un sottoinsieme dell'intelligenza artificiale.",
            "Python è un linguaggio di programmazione di alto livello molto usato.",
            "L'elaborazione del linguaggio naturale consente di comprendere il testo.",
            "Il tempo è bellissimo oggi e il sole splende intensamente."
        ]
    }
    
    train_texts, train_labels = [], []
    test_texts, test_labels = [], []
    
    # Use first 4 samples for training, last 1 for testing
    for lang, texts in samples.items():
        train_texts.extend(texts[:4])
        train_labels.extend([lang] * 4)
        test_texts.extend(texts[4:])
        test_labels.extend([lang])
    
    return train_texts, train_labels, test_texts, test_labels


def load_data_from_json(filepath: str) -> Tuple[List[str], List[str]]:
    """
    Load training data from JSON file.
    
    Supports two formats:
    1. List of objects: [{"text": "...", "language": "en"}, ...]
    2. Object with keys: {"texts": ["..."], "labels": ["..."]}
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Tuple of (texts, labels)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If JSON format is invalid
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            # Format: [{"text": "...", "language": "..."}, ...]
            texts = []
            labels = []
            for i, item in enumerate(data):
                if 'text' not in item or 'language' not in item:
                    raise ValueError(f"Item {i} missing 'text' or 'language' key")
                texts.append(item['text'])
                labels.append(item['language'])
                
        elif isinstance(data, dict):
            if 'texts' in data and 'labels' in data:
                texts = data['texts']
                labels = data['labels']
            else:
                raise ValueError(
                    "Dict format must contain 'texts' and 'labels' keys"
                )
        else:
            raise ValueError("JSON must be a list or dictionary")
        
        if len(texts) != len(labels):
            raise ValueError("Number of texts and labels must match")
        
        logger.info(f"Loaded {len(texts)} samples from {filepath}")
        return texts, labels
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {e}")
    except Exception as e:
        raise ValueError(f"Error loading data: {e}")


def save_json_results(data: Dict, output_path: Path, filename: str) -> None:
    """
    Save results to JSON file in output directory.
    
    Args:
        data: Dictionary to save
        output_path: Directory path
        filename: Output filename
        
    Raises:
        IOError: If file cannot be written
    """
    try:
        filepath = output_path / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")
        raise


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Language Detection using Character N-grams',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train with sample data:
    python main.py --generate-sample --evaluate --output output/
  
  Train with custom JSON data:
    python main.py --train data/train.json --test data/test.json --output output/
  
  Predict single text:
    python main.py --predict "Hello world" --model output/language_detector.pkl
  
  Predict from file:
    python main.py --predict input.txt --file --model output/language_detector.pkl
        """
    )
    
    parser.add_argument(
        '--train',
        type=str,
        metavar='PATH',
        help='Path to training data JSON file'
    )
    
    parser.add_argument(
        '--test',
        type=str,
        metavar='PATH',
        help='Path to test data JSON file for evaluation'
    )
    
    parser.add_argument(
        '--predict',
        type=str,
        metavar='TEXT',
        help='Text to classify (or file path if --file flag is set)'
    )
    
    parser.add_argument(
        '--file',
        action='store_true',
        help='Treat --predict argument as file path'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='output/language_detector.pkl',
        metavar='PATH',
        help='Path to save/load model (default: output/language_detector.pkl)'
    )
    
    parser.add_argument(
        '--generate-sample',
        action='store_true',
        help='Generate and use sample data for demonstration'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate model performance after training'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        metavar='DIR',
        help='Output directory for results (default: output)'
    )
    
    parser.add_argument(
        '--ngram-min',
        type=int,
        default=2,
        metavar='N',
        help='Minimum n-gram size (default: 2)'
    )
    
    parser.add_argument(
        '--ngram-max',
        type=int,
        default=4,
        metavar='N',
        help='Maximum n-gram size (default: 4)'
    )
    
    return parser.parse_args()


def main() -> int:
    """
    Main execution function.
    
    Returns:
        Exit code (0 for success, 1 for error)
    """
    args = parse_arguments()
    
    # Ensure output directory exists
    try:
        output_dir = ensure_output_dir(args.output)
    except Exception:
        return 1
    
    detector: Optional[NGramLanguageDetector] = None
    
    try:
        # Mode 1: Training (with sample data or provided files)
        if args.generate_sample or args.train:
            
            # Load data
            if args.generate_sample:
                logger.info("Generating sample multilingual dataset...")
                train_texts, train_labels, test_texts, test_labels = generate_sample_data()
                logger.info(f"Sample data: {len(train_texts)} train, {len(test_texts)} test")
            else:
                # Load user-provided training data
                logger.info(f"Loading training data from {args.train}")
                train_texts, train_labels = load_data_from_json(args.train)
                
                # Load test data if provided
                test_texts, test_labels = None, None
                if args.test:
                    logger.info(f"Loading test data from {args.test}")
                    test_texts, test_labels = load_data_from_json(args.test)
            
            # Initialize and train model
            detector = NGramLanguageDetector(
                ngram_range=(args.ngram_min, args.ngram_max)
            )
            
            detector.train(train_texts, train_labels)
            
            # Save model
            model_path = Path(args.model)
            if not model_path.is_absolute():
                model_path = output_dir / model_path.name
            detector.save(model_path)
            
            # Evaluation
            if args.evaluate:
                if test_texts is None or test_labels is None:
                    logger.warning("No test data provided for evaluation")
                else:
                    logger.info("Evaluating model performance...")
                    results = detector.evaluate(test_texts, test_labels)
                    
                    # Print summary
                    print("\n" + "="*60)
                    print("EVALUATION RESULTS")
                    print("="*60)
                    print(f"Total samples: {results['support']}")
                    print(f"Accuracy: {results['accuracy']:.4f}")
                    print(f"Macro Avg - Precision: {results['macro_avg']['precision']:.4f}, "
                          f"Recall: {results['macro_avg']['recall']:.4f}, "
                          f"F1: {results['macro_avg']['f1-score']:.4f}")
                    print("\nPer-language metrics:")
                    
                    report = results['classification_report']
                    for lang in sorted(report.keys()):
                        if lang not in ['accuracy', 'macro avg', 'weighted avg']:
                            metrics = report[lang]
                            print(f"  {lang.upper():>3}: "
                                  f"Precision={metrics['precision']:.3f}, "
                                  f"Recall={metrics['recall']:.3f}, "
                                  f"F1={metrics['f1-score']:.3f}, "
                                  f"Support={int(metrics['support'])}")
                    
                    # Save detailed results
                    save_json_results(results, output_dir, "evaluation_results.json")
        
        # Mode 2: Prediction
        if args.predict:
            # Load model if not already loaded
            if detector is None:
                model_path = Path(args.model)
                if not model_path.exists():
                    logger.error(f"Model file not found: {model_path}")
                    logger.error("Train a model first using --train or --generate-sample")
                    return 1
                detector = NGramLanguageDetector.load(model_path)
            
            # Get input text
            if args.file:
                try:
                    with open(args.predict, 'r', encoding='utf-8') as f:
                        text = f.read()
                    logger.info(f"Loaded text from file: {args.predict}")
                except Exception as e:
                    logger.error(f"Error reading file: {e}")
                    return 1
            else:
                text = args.predict
            
            if not text.strip():
                logger.error("Input text is empty")
                return 1
            
            # Predict
            prediction = detector.predict(text)
            probabilities = detector.predict_proba(text)
            
            # Get top 3 predictions
            top_3 = sorted(
                probabilities[0].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:3]
            
            # Prepare results
            results = {
                'input_preview': text[:100] + "..." if len(text) > 100 else text,
                'predicted_language': prediction[0],
                'confidence': float(probabilities[0][prediction[0]]),
                'top_3_predictions': [
                    {'language': lang, 'probability': float(prob)} 
                    for lang, prob in top_3
                ]
            }
            
            # Display results
            print("\n" + "="*60)
            print("PREDICTION RESULTS")
            print("="*60)
            print(f"Input: {results['input_preview'][:80]}")
            print(f"\nPredicted Language: {results['predicted_language'].upper()}")
            print(f"Confidence: {results['confidence']:.4f} ({results['confidence']*100:.2f}%)")
            print("\nTop 3 predictions:")
            for i, pred in enumerate(results['top_3_predictions'], 1):
                bar = "█" * int(pred['probability'] * 20)  # Simple bar chart
                print(f"  {i}. {pred['language'].upper():<3}: "
                      f"{pred['probability']:.4f} {bar}")
            
            # Save results
            save_json_results(results, output_dir, "prediction_results.json")
        
        # If no action specified
        if not (args.train or args.generate_sample or args.predict):
            logger.error("No action specified. Use --help for usage information.")
            return 1
            
        return 0
        
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        return 130
    except Exception as e:
        logger.error(f"Application error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())