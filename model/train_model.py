import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils import shuffle

def train_fake_news_model(true_csv_path, fake_csv_path):
    print("Step 1: Loading datasets...")
    try:
        df_true = pd.read_csv(true_csv_path)
        df_fake = pd.read_csv(fake_csv_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please extract True.csv and Fake.csv into the 'archive' folder.")
        return
        
    print("Step 2: Assigning labels (1 for REAL, 0 for FAKE)...")
    # Add a target column where 1 represents Real news and 0 represents Fake news
    df_true['label'] = 1
    df_fake['label'] = 0
    
    print("Step 3: Combining and shuffling the datasets...")
    # Concatenate both dataframes into a single dataframe
    df = pd.concat([df_true, df_fake], ignore_index=True)
    
    # Shuffle the data to prevent the model from learning an unintended order
    df = shuffle(df, random_state=42).reset_index(drop=True)
    
    print("Step 4: Creating input features (combining title and text)...")
    # Combine title and text to provide the maximum context to the model
    # Convert everything to string and handle any missing values
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')
    df['full_content'] = df['title'] + " " + df['text']
    
    X = df['full_content']
    y = df['label']
    
    print("Step 5: Splitting data strictly with stratify to prevent bias...")
    # 'stratify=y' ensures the train and test sets have the SAME proportion of 1s and 0s
    # This directly prevents the model from becoming biased towards one dominant class
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Step 6: Vectorizing text data with TF-IDF...")
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    
    # Fit the vectorizer on the TRAINING data only to avoid data leakage
    X_train_tfidf = vectorizer.fit_transform(X_train)
    # Transform the TEST data using the fitted vectorizer
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Step 7: Training Logistic Regression model...")
    # We use class_weight='balanced' as an extra safety measure against class imbalance
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    
    print("Step 8: Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report (0 = FAKE, 1 = REAL):")
    print(classification_report(y_test, y_pred))
    
    print("\nStep 9: Saving model and vectorizer...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'model.pkl')
    vectorizer_path = os.path.join(script_dir, 'vectorizer.pkl')
    
    with open(model_path, 'wb') as model_file:
        pickle.dump(model, model_file)
        
    with open(vectorizer_path, 'wb') as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)
        
    print(f"Model saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")

if __name__ == "__main__":
    # Adjust paths based on where your archive folder is located relative to terminal execution
    true_csv = os.path.join('archive', 'True.csv')
    fake_csv = os.path.join('archive', 'Fake.csv')
    
    train_fake_news_model(true_csv, fake_csv)
