import os
import pandas as pd
from best_model import BestPriceModel

def generate_submission():
    """Generate final test predictions for submission"""
    DATASET_FOLDER = 'dataset/'
    
    print("="*60)
    print("GENERATING FINAL SUBMISSION")
    print("="*60)
    
    # Load test data
    print("\n[1/4] Loading test data...")
    test_df = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
    print(f"✓ Test samples: {len(test_df)}")
    
    # Check test data
    print(f"✓ Columns: {list(test_df.columns)}")
    print(f"✓ Missing values: {test_df.isnull().sum().sum()}")
    
    # Load trained model
    print("\n[2/4] Loading trained model...")
    model = BestPriceModel()
    
    try:
        model.load_model('model_best.pkl')
        print("✓ Model loaded successfully")
    except FileNotFoundError:
        print("❌ Error: model_best.pkl not found!")
        print("Please run: python best_model.py first")
        return None
    
    # Generate predictions
    print("\n[3/4] Generating predictions for 75,000 samples...")
    print("This will take 5-10 minutes...")
    
    sample_ids, predictions = model.predict(test_df)
    
    # Create output dataframe
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'price': predictions
    })
    
    # Verify output
    print("\n[4/4] Verifying output...")
    print(f"✓ Total predictions: {len(output_df)}")
    print(f"✓ Sample IDs match: {len(output_df) == len(test_df)}")
    print(f"✓ No missing values: {output_df.isnull().sum().sum() == 0}")
    print(f"✓ All prices positive: {(output_df['price'] > 0).all()}")
    print(f"✓ Price range: ${output_df['price'].min():.2f} - ${output_df['price'].max():.2f}")
    
    # Save predictions
    output_file = os.path.join(DATASET_FOLDER, 'test_out.csv')
    output_df.to_csv(output_file, index=False)
    
    print("\n" + "="*60)
    print("SUBMISSION FILE CREATED!")
    print("="*60)
    print(f"📄 File: {output_file}")
    print(f"📊 Samples: {len(output_df)}")
    
    print(f"\n📈 Prediction Statistics:")
    print(output_df['price'].describe())
    
    # Show sample predictions
    print(f"\n🔍 Sample Predictions:")
    print(output_df.head(10).to_string(index=False))
    
    # Compare format with sample
    try:
        sample_out = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test_out.csv'))
        print(f"\n✅ Format Verification:")
        print(f"   Expected columns: {list(sample_out.columns)}")
        print(f"   Your columns: {list(output_df.columns)}")
        print(f"   Format match: {list(sample_out.columns) == list(output_df.columns)}")
    except:
        print("\n⚠️  Could not verify format (sample_test_out.csv not found)")
    
    print("\n" + "="*60)
    print("✅ READY FOR SUBMISSION!")
    print("="*60)
    print(f"\n📤 Upload file: {output_file}")
    print("📋 Prepare documentation describing your approach")
    print("="*60)
    
    return output_df

if __name__ == "__main__":
    try:
        output = generate_submission()
        if output is not None:
            print("\n✅ Success! Submission file is ready.")
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Make sure model_best.pkl exists (run best_model.py first)")
        print("2. Check that dataset/test.csv exists")
        print("3. Verify you have enough disk space")
        raise
