import pandas as pd

print("--- Final Blend ---")

# Load the results from your two completed models
strong_text_model = pd.read_csv('test_out_final.csv')
fast_image_model = pd.read_csv('test_out_super_fast_advanced.csv')

# Sort to ensure they match
strong_text_model = strong_text_model.sort_values('sample_id').reset_index(drop=True)
fast_image_model = fast_image_model.sort_values('sample_id').reset_index(drop=True)

# Blend them, giving slightly more weight to the model with image features
blended_price = (strong_text_model['price'] * 0.45) + (fast_image_model['price'] * 0.55)

final_submission = pd.DataFrame({
    'sample_id': strong_text_model['sample_id'],
    'price': blended_price
})

final_submission.to_csv('final_blended_submission.csv', index=False)

print("\n--- VICTORY! ---")
print("File 'final_blended_submission.csv' is ready.")
print("SUBMIT THIS FILE NOW!")