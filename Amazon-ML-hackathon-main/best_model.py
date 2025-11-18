import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
import pickle

from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Embedding, Conv1D, GlobalMaxPool1D, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

# ----------------------------
# Global Configuration (Aggressive Training)
# ----------------------------
SEED = 42
N_FOLDS = 5
EPOCHS = 150 # Increased Max Epochs
BATCH_SIZE = 32 # Reduced for stronger gradient updates
LEARNING_RATE = 0.001
PATIENCE = 15 # Increased patience for deep model convergence

# Text/CNN Config
MAX_VOCAB = 30000 # Increased vocabulary size
MAX_SEQ_LEN = 150
EMBEDDING_DIM = 128 # Increased embedding dimension
ENSEMBLE_SEEDS = [42, 101] # Use multiple seeds for better generalization

np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
# ----------------------------

# Custom Loss function for potentially better SMAPE convergence
def log_cosh_loss(y_true, y_pred):
    # This loss function is smoother than MSE and often more robust to outliers
    err = y_pred - y_true
    return tf.math.log(tf.cosh(err))

class BestPriceModelHybrid:
    def __init__(self, seeds=ENSEMBLE_SEEDS):
        self.scaler = StandardScaler()
        self.unit_encoder = LabelEncoder()
        self.tokenizer = Tokenizer(num_words=MAX_VOCAB)
        self.max_seq_len = MAX_SEQ_LEN
        self.models = [] 
        self.input_dim_structured = None
        self.seeds = seeds

    # --- Feature Parsing (from robust solution) ---
    def parse_catalog_content(self, catalog_text):
        if pd.isna(catalog_text): catalog_text = ""
        features = {}
        text = catalog_text
        
        name_match = re.search(r'Item Name:\s*(.+?)(?:\n|Value:|$)', text, re.DOTALL | re.IGNORECASE)
        features['item_name'] = name_match.group(1).strip() if name_match else ""
        value_match = re.search(r'Value:\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
        unit_match = re.search(r'Unit:\s*([A-Za-z0-9/]+)', text, re.IGNORECASE)
        features['value'] = float(value_match.group(1)) if value_match else 0.0
        features['unit'] = unit_match.group(1).strip() if unit_match else "Unknown"
        features['bullet_count'] = len(re.findall(r'Bullet Point\s*\d*:|•|-\s', text))
        features['has_description'] = int(bool(re.search(r'Product Description:', text, re.IGNORECASE)))
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['avg_word_length'] = features['text_length'] / (features['word_count'] + 1)
        features['full_text'] = text

        keywords = ['pack', 'bottle', 'case', 'box', 'ounce', 'pound', 'gram', 'kg', 'litre', 'ml']
        for keyword in keywords: features[f'has_{keyword}'] = int(keyword.lower() in text.lower())
        
        numbers = re.findall(r'\b\d+\.?\d*\b', text)
        features['num_count'] = len(numbers)
        features['max_number'] = max([float(n) for n in numbers]) if numbers else 0.0
        return features

    # --- Feature Preparation (for dual input) ---
    def prepare_features(self, df, is_train=True):
        print(f"Extracting features from {len(df)} samples...")
        rows = []
        texts = []
        for r in tqdm(df.itertuples(index=False), total=len(df)):
            f = self.parse_catalog_content(getattr(r, 'catalog_content'))
            rows.append(f)
            texts.append(f['full_text'])
        feature_df = pd.DataFrame(rows)

        # 1. Text Sequence Features (Input for CNN)
        if is_train:
            self.tokenizer.fit_on_texts(texts)
        text_sequences = self.tokenizer.texts_to_sequences(texts)
        X_text = pad_sequences(text_sequences, maxlen=self.max_seq_len)

        # 2. Structured Features (Input for DNN)
        X_num = pd.DataFrame()
        # Richer set of engineered features
        X_num['value'] = feature_df['value'].astype(np.float32)
        X_num['log_value'] = np.log1p(X_num['value']).astype(np.float32)
        X_num['bullet_count'] = feature_df['bullet_count'].fillna(0).astype(np.float32)
        X_num['has_description'] = feature_df['has_description'].astype(np.int8)
        X_num['log_text_length'] = np.log1p(feature_df['text_length']).astype(np.float32)
        X_num['log_word_count'] = np.log1p(feature_df['word_count']).astype(np.float32)
        X_num['max_number'] = feature_df['max_number'].astype(np.float32)
        X_num['log_max_number'] = np.log1p(feature_df['max_number']).astype(np.float32)
        X_num['value_x_bullet'] = (X_num['value'] * X_num['bullet_count']).astype(np.float32)
        X_num['value_per_word'] = (X_num['value'] / (feature_df['word_count'] + 1)).astype(np.float32)
        
        for col in feature_df.columns: # Keyword flags
            if col.startswith('has_'): X_num[col] = feature_df[col].astype(np.int8)

        # Unit encoding (Corrected robust logic)
        unit_values = feature_df['unit'].fillna('Unknown').astype(str)
        if is_train:
            unique_units = unit_values.unique().tolist()
            if 'Unknown' not in unique_units: unique_units.append('Unknown')
            self.unit_encoder.fit(unique_units)
            X_num['unit_encoded'] = self.unit_encoder.transform(unit_values).astype(np.int32)
        else:
            known_units = set(self.unit_encoder.classes_)
            safe_units = unit_values.apply(lambda x: x if x in known_units else 'Unknown')
            X_num['unit_encoded'] = self.unit_encoder.transform(safe_units).astype(np.int32)
            
        # Scaling
        if is_train:
            X_scaled = self.scaler.fit_transform(X_num.values).astype(np.float32)
            self.input_dim_structured = X_scaled.shape[1]
        else:
            X_scaled = self.scaler.transform(X_num.values).astype(np.float32)

        return [X_text, X_scaled]

    # --- Hybrid Model Architecture (Optimized) ---
    def _build_model(self):
        # 1. Text (CNN) Branch
        vocab_size = len(self.tokenizer.word_index) + 1
        text_input = Input(shape=(self.max_seq_len,), name='text_input')
        
        text_emb = Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=self.max_seq_len)(text_input)
        
        # Multiple Conv1D Layers (with more capacity)
        convs = []
        filter_sizes = [3, 4, 5]
        for fsz in filter_sizes:
            conv = Conv1D(filters=256, kernel_size=fsz, activation='relu', padding='valid')(text_emb) # Increased filters
            pool = GlobalMaxPool1D()(conv)
            convs.append(pool)
            
        text_feature = Concatenate(name='text_concat')(convs)
        text_feature = Dropout(0.4)(text_feature) # Increased dropout
        text_feature = Dense(128, activation='relu', name='text_dense')(text_feature)
        text_feature = BatchNormalization()(text_feature)
        
        # 2. Structured Data (DNN) Branch
        structured_input = Input(shape=(self.input_dim_structured,), name='structured_input')
        
        structured_dense = Dense(256, activation='relu', name='struct_dense_1')(structured_input) # Increased nodes
        structured_dense = BatchNormalization()(structured_dense)
        structured_dense = Dropout(0.3)(structured_dense)
        
        structured_dense = Dense(128, activation='relu', name='struct_dense_2')(structured_dense)
        structured_dense = BatchNormalization()(structured_dense)
        structured_dense = Dropout(0.3)(structured_dense)
        
        # 3. Merging
        merged = Concatenate(name='merge_layer')([text_feature, structured_dense])
        
        final_dense = Dense(64, activation='relu', name='final_dense_1')(merged)
        final_dense = Dropout(0.2)(final_dense)
        output = Dense(1, activation='linear', name='output_layer')(final_dense)
        
        model = Model(inputs=[text_input, structured_input], outputs=output)
        
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE), 
            loss=log_cosh_loss, # Custom robust loss
            metrics=['mse', 'mae']
        )
        return model

    # --- Metric (SMAPE) ---
    def smape(self, y_true, y_pred):
        y_true = np.array(y_true, dtype=np.float64)
        y_pred = np.array(y_pred, dtype=np.float64)
        denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
        diff = np.abs(y_true - y_pred)
        mask = denom == 0
        safe = np.where(mask, 0.0, diff / denom)
        return 100.0 * np.mean(safe)

    # --- Training Logic (with Seed Ensemble) ---
    def train_model(self, train_df):
        print("Preparing training features...")
        
        # Prepare features and set up model structure
        X_all = self.prepare_features(train_df, is_train=True)
        y_log = np.log1p(train_df['price'].values)
        y_true_orig = train_df['price'].values
        
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        
        # Array to store OOF predictions for overall CV SMAPE
        oof_predictions_log = np.zeros(len(y_log))
        oof_count = np.zeros(len(y_log)) # To handle averaging across seeds in OOF
        self.models = []
        
        print(f"\nTraining with {N_FOLDS}-fold CV and {len(self.seeds)} seeds (Hybrid CNN)...")
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_all[0])):
            print(f"\n--- Fold {fold + 1}/{N_FOLDS} ---")
            
            X_train_text, X_val_text = X_all[0][train_idx], X_all[0][val_idx]
            X_train_struct, X_val_struct = X_all[1][train_idx], X_all[1][val_idx]
            y_train, y_val = y_log[train_idx], y_log[val_idx]
            
            val_preds_accum = np.zeros(len(val_idx))

            for seed_idx, seed in enumerate(self.seeds):
                # Set TensorFlow seed per model
                tf.random.set_seed(seed)
                
                # Rebuild model for each seed/fold combination
                model = self._build_model()
                
                callbacks = [
                    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=0),
                    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6, verbose=0)
                ]
                
                print(f"  > Training Seed {seed_idx + 1}/{len(self.seeds)}...")
                model.fit(
                    x=[X_train_text, X_train_struct],
                    y=y_train,
                    validation_data=([X_val_text, X_val_struct], y_val),
                    epochs=EPOCHS, 
                    batch_size=BATCH_SIZE,
                    callbacks=callbacks,
                    verbose=1
                )
                
                self.models.append(model)
                
                # Predict and accumulate (log space)
                val_preds_log = model.predict([X_val_text, X_val_struct], verbose=0).flatten()
                val_preds_accum += val_preds_log

            # Average predictions across seeds for this fold
            val_preds_log_avg = val_preds_accum / len(self.seeds)
            oof_predictions_log[val_idx] = val_preds_log_avg
            oof_count[val_idx] = 1 # Mark as predicted

            # Calculate fold SMAPE
            val_preds_orig = np.maximum(np.expm1(val_preds_log_avg), 0.01)
            y_val_orig = np.expm1(y_val)
            fold_smape = self.smape(y_val_orig, val_preds_orig)
            print(f"Fold {fold + 1} SMAPE: {fold_smape:.4f}")

        # Final OOF SMAPE
        oof_predictions_orig = np.maximum(np.expm1(oof_predictions_log), 0.01)
        overall_smape = self.smape(y_true_orig, oof_predictions_orig)
        print(f"\n{'='*50}")
        print(f"Overall CV SMAPE (Hybrid CNN Ensemble): {overall_smape:.4f}")
        print(f"{'='*50}")
        
        return overall_smape

# ----------------------------
# Main Script
# ----------------------------
if __name__ == "__main__":
    
    DATASET_FOLDER = 'dataset'
    MODEL_FILE = 'model_best_cnn_optimized.pkl'

    print("Loading training data...")

    train_path = os.path.join(DATASET_FOLDER, "train.csv")

    if not os.path.exists(train_path):
        print(f"❌ Could not find file: {train_path}. Creating dummy data for demonstration.")
        os.makedirs(DATASET_FOLDER, exist_ok=True)
        # Creating a larger dummy set for better model performance demo
        N_DUMMY = 1000 
        data = {
            'sample_id': range(N_DUMMY),
            'price': np.random.uniform(1.0, 100.0, N_DUMMY),
            'catalog_content': [
                f"Item Name: Item {i} {('Deluxe' if i%10==0 else '')}\nValue: {np.random.rand()*10:.2f}\nUnit: {'lb' if i%2 else 'oz'}\nBullet Point 1: Feature A.\nProduct Description: High quality product in a {('pack' if i%5==0 else 'box')}." for i in range(N_DUMMY)
            ]
        }
        train_df = pd.DataFrame(data)
    else:
        train_df = pd.read_csv(train_path)

    print(f"✅ Loaded training data: {train_df.shape[0]} rows, {train_df.shape[1]} columns")

    model_trainer = BestPriceModelHybrid()
    smape_score = model_trainer.train_model(train_df)
    
    # NOTE: You would typically save the model here
    # model_trainer.save_model(MODEL_FILE)

    print("\n🎉 Training complete!")
    print(f"Final Model SMAPE: {smape_score:.4f}")