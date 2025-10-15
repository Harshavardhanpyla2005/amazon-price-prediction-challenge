import pandas as pd
import numpy as np
import re
import os
import gc
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
import lightgbm as lgb
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

print("--- FAST ADVANCED SCRIPT (USING PRE-DOWNLOADED IMAGES) ---")

# --- Configuration ---
IMAGE_DIR = "product_images"
IMG_WIDTH, IMG_HEIGHT = 224, 224

# --- Functions (modified for speed) ---
def get_local_image_path(sample_id):
    """Checks if an image exists locally, does NOT download."""
    filepath = os.path.join(IMAGE_DIR, f"{sample_id}.jpg")
    if os.path.exists(filepath):
        return filepath
    return None

def preprocess_image(img_path):
    try:
        img = keras_image.load_img(img_path, target_size=(IMG_WIDTH, IMG_HEIGHT))
        img_array = keras_image.img_to_array(img)
        img_array_expanded = np.expand_dims(img_array, axis=0)
        return preprocess_input(img_array_expanded)
    except Exception:
        return None

def get_image_embeddings(df, model):
    embeddings = []
    print("   - Generating embeddings from existing images...")
    for img_path in tqdm(df['local_image_path']):
        if img_path:
            processed_img = preprocess_image(img_path)
            if processed_img is not None:
                embedding = model.predict(processed_img, verbose=0).flatten()
                embeddings.append(embedding)
            else:
                embeddings.append(np.zeros(2048))
        else:
            embeddings.append(np.zeros(2048))
    return np.array(embeddings)

# --- Main Execution ---
print("Step 1/4: Loading data...")
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')
y_train = np.log1p(train_df['price'])

print("Step 2/4: Processing features...")
# --- Image Features (NO DOWNLOAD) ---
print("   - Finding pre-downloaded images...")
train_df['local_image_path'] = train_df['sample_id'].apply(get_local_image_path)
test_df['local_image_path'] = test_df['sample_id'].apply(get_local_image_path)

base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
train_image_features = get_image_embeddings(train_df, base_model)
test_image_features = get_image_embeddings(test_df, base_model)

# --- Text Features ---
print("   - Creating text features...")
def extract_ipq(text):
    if not isinstance(text, str): return 1
    match = re.search(r'(?:pack of|set of|pk of|pack|count|of)\s*(\d+)', text, re.IGNORECASE)
    if match: return min(int(match.group(1)), 100)
    return 1
train_df['ipq'] = train_df['catalog_content'].apply(extract_ipq)
test_df['ipq'] = test_df['catalog_content'].apply(extract_ipq)

common_brands = ['sony', 'samsung', 'apple', 'nike', 'adidas', 'lego', 'marvel', 'disney', 'hasbro', 'kitchenaid', 'cuisinart', 'panasonic', 'lg']
def find_brand(text):
    text_lower = str(text).lower()
    for brand in common_brands:
        if brand in text_lower:
            return brand
    return 'other'
train_df['brand'] = train_df['catalog_content'].apply(find_brand)
test_df['brand'] = test_df['catalog_content'].apply(find_brand)

train_df['catalog_content'] = train_df['catalog_content'].fillna('')
test_df['catalog_content'] = test_df['catalog_content'].fillna('')

tfidf = TfidfVectorizer(max_features=50000, stop_words='english', ngram_range=(1, 3))
X_train_text = tfidf.fit_transform(train_df['catalog_content'])
X_test_text = tfidf.transform(test_df['catalog_content'])

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
train_brand_features = ohe.fit_transform(train_df[['brand']])
test_brand_features = ohe.transform(test_df[['brand']])

X_train_ipq = train_df[['ipq']].values
X_test_ipq = test_df[['ipq']].values

X_train_combined = hstack([X_train_text, X_train_ipq, train_brand_features, train_image_features]).tocsr()
X_test_combined = hstack([X_test_text, X_test_ipq, test_brand_features, test_image_features]).tocsr()

print("Step 3/4: Training a single fast model...")
lgb_params = {'objective': 'regression_l1', 'n_estimators': 1000, 'learning_rate': 0.02, 'verbose': -1, 'n_jobs': -1, 'seed': 42}
model = lgb.LGBMRegressor(**lgb_params)
model.fit(X_train_combined, y_train)

print("Step 4/4: Generating predictions...")
predictions_log = model.predict(X_test_combined)
predictions = np.expm1(predictions_log)
predictions[predictions < 0] = train_df['price'].min()

# This is the correct final block
submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': predictions
})
submission_df.to_csv('test_out_fast_advanced.csv', index=False)

print("--- Fast Advanced Model Complete ---")