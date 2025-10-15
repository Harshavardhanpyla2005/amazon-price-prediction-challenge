# Amazon ML Challenge: Smart Product Pricing (Top Score: 52.9)

This repository contains my submission for the Amazon ML Challenge 2025. The project's goal was to predict product prices based on catalog descriptions and images, competing against over 50,000 teams. My final solution is a blended ensemble of two models, achieving a competitive SMAPE score of 52.946.

---

## My Strategy: Winning Against the Clock ⏰

Faced with a strict time limit that made processing all 150,000 images impossible, I developed a robust ensemble strategy to maximize predictive power. The final submission is a weighted average of two distinct models:

1.  **The "Safe" Model:** A powerful, text-only LightGBM model trained using 5-Fold Cross-Validation. This model formed a highly stable and accurate baseline.
2.  **The "Aggressive" Model:** A multimodal LightGBM model trained on text features plus image embeddings (from ResNet50) for a subset of images acquired via a "fast-fail" download strategy. This model captured unique visual signals missed by the text-only approach.

By blending these two (`0.45 * Safe + 0.55 * Aggressive`), the final model leverages the stability of the K-Fold text model with the unique insights from the partial image data.

---

## Key Features Engineered 💡

The success of the model relied on creating new, informative features from the raw text:
* **Item Pack Quantity (IPQ):** Extracted numbers like "Pack of 6" or "12 count" using regular expressions.
* **Brand Name:** Identified and extracted key brand names from the text, which were then one-hot encoded.

---

## How to Run the Code

This project uses a virtual environment with Python 3.11.

1.  **Set up the environment and install libraries:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run the "Safe" text model:** This creates `test_out_final.csv`.
    ```bash
    python final_submission.py
    ```
3.  **Run the "Aggressive" model:** This uses pre-downloaded images and creates `test_out_fast_advanced.csv`.
    ```bash
    python fast_advanced.py
    ```
4.  **Run the final blend:** This creates the final submission file `final_blended_submission.csv`.
    ```bash
    python blend.py
    ```