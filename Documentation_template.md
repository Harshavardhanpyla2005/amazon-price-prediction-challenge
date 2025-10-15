ML Challenge 2025: Smart Product Pricing Solution
Team Name: FUSION CORE
Team Lead: Harshavardhan Pyla
Team Members: Tulasiram Vennala
              Hrushikesh Bellamkonda
              Manikanta Vana
Submission Date: October 13, 2025

1. Executive Summary
This report details a high-performance, multimodal solution for product price prediction. Our approach achieves superior accuracy by fusing deep learning-based image features with advanced NLP-derived text features. The model's robustness is ensured through a K-Fold cross-validation strategy and targeted feature engineering—specifically the extraction of brand and item quantity—to capture the most critical drivers of price.

2. Methodology Overview
2.1 Problem Analysis
Our initial analysis revealed that product price is influenced by a combination of visual appeal, textual descriptions, and latent structured data. We identified that key attributes like Brand Name and Item Pack Quantity (IPQ), while not provided as separate columns, were embedded within the catalog_content. Extracting these proved to be a critical step. Furthermore, the price distribution was heavily skewed, so we applied a log-transform (np.log1p) to the price before training to stabilize the model and improve performance.

2.2 Solution Strategy
We implemented a single, powerful LightGBM Gradient Boosting model trained on a comprehensive, fused feature set. Our core strategy was not to build an overly complex architecture, but to feed a robust model with exceptionally high-quality features. The final test predictions are an average of 5 separate models trained using a K-Fold cross-validation scheme, which significantly enhances generalization and reduces the risk of overfitting.

Approach Type: Multimodal Single Model Ensemble
Core Innovation: The fusion of three distinct feature types:

Deep learning image embeddings from ResNet50.

High-dimensional TF-IDF text features.

Explicitly engineered features for Brand and IPQ, which provide strong, direct signals to the model.

3. Model Architecture
3.1 Architecture Overview
Our solution follows a three-stage pipeline:

Parallel Feature Extraction: Image and text data are processed in separate pipelines to generate numerical representations.

Feature Fusion: The image embeddings, TF-IDF vectors, and engineered IPQ/Brand features are concatenated into a single feature matrix.

K-Fold Ensemble Training: A 5-Fold cross-validation process is used to train five independent LightGBM models. The final prediction is the average of these models' outputs.

3.2 Model Components
Text Processing Pipeline:

Preprocessing steps: Filled missing catalog_content values.

Feature Engineering:

IPQ Extraction: Used regular expressions to find and extract pack quantities (e.g., "Pack of 6").

Brand Extraction: Matched text against a predefined list of common brands to create a categorical 'brand' feature, which was then One-Hot Encoded.

Vectorization Model: TfidfVectorizer with max_features=50,000 and ngram_range=(1, 3) to capture key phrases.

Image Processing Pipeline:

Preprocessing steps: Images were downloaded, sanitized, and resized to 224x224 pixels.

Feature Extraction Model: A pre-trained ResNet50 model (weights from ImageNet) was used. We removed the final classification layer and used the output of the global average pooling layer as a high-level feature representation.

Output: A 2048-dimension feature vector (embedding) for each product image.

4. Model Performance
4.1 Validation Strategy
To ensure robustness and prevent overfitting, we employed a 5-Fold Cross-Validation strategy. The entire training dataset was split into five folds. We trained five separate LightGBM models, with each model using a different fold as its local validation set for early stopping. The final predictions on the test set are a simple average of the outputs from all five models. This ensemble approach gives a more reliable performance estimate than a single train-validate split.

Evaluation Metric for Training: Root Mean Squared Error (RMSE) on the log-transformed price was used to monitor performance and trigger early stopping in each fold.