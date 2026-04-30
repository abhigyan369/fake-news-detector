# 📰 Fake News Detection Web App
live link - https://fake-news-detector-1ylq.onrender.com/

A full-stack machine learning web application that detects whether a news article is **Fake or Real** using Natural Language Processing (NLP) and a trained classification model.

<img width="1466" height="878" alt="image" src="https://github.com/user-attachments/assets/60797ec5-83f0-44ac-992d-510551669b02" />

---

## 📌 Features

* 🔍 Real-time fake news detection
* 🧠 Machine Learning-based prediction
* ⚡ Fast and lightweight Flask backend
* 🎯 TF-IDF text vectorization
* 🧾 Clean and minimal UI
* 📊 Easy to extend with advanced features

---

## 🛠️ Tech Stack

### 🔹 Backend

* Python
* Flask

### 🔹 Machine Learning

* scikit-learn
* TF-IDF Vectorizer
* Logistic Regression

### 🔹 Frontend

* HTML
* CSS

---

## ⚙️ How It Works

1. User enters a news article/text
2. Text is preprocessed (cleaning, normalization)
3. Converted into numerical features using TF-IDF
4. Logistic Regression model predicts:

   * ✅ Real News
   * ❌ Fake News
5. Result is displayed instantly on the UI

---

## 📁 Project Structure

```
fake-news-app/
│
├── app.py                  # Flask backend
├── requirements.txt        # Dependencies
│
├── model/
│   ├── train_model.py      # Model training script
│   ├── model.pkl           # Trained ML model
│   └── vectorizer.pkl      # TF-IDF vectorizer
│
├── templates/
│   └── index.html          # Frontend UI
│
├── static/
│   ├── style.css           # Styling
│   └── images/             # Assets
│
└── README.md
```

---

## ▶️ Run Locally

### 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
cd fake-news-detector
```

---

### 2. Create virtual environment

```
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

---

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

### 4. Train the model (if not already available)

```
python model/train_model.py
```

---

### 5. Run the application

```
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

---

## 📊 Model Details

* **Algorithm:** Logistic Regression
* **Vectorization:** TF-IDF
* **Problem Type:** Binary Classification (Fake / Real)

---

## 🔮 Future Improvements

* 📈 Confidence score (probability)
* 🌐 URL-based news detection
* 🧠 Deep learning model (LSTM / BERT)
* 🎨 Advanced UI (React + Dark Mode)
* 📊 Dashboard for analytics

---

## 🤝 Contributing

Contributions are welcome!
Feel free to fork this repo and submit a pull request.

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 👨‍💻 Author

**Your Name**

* GitHub: https://github.com/abhigyan369

---

## ⭐ Show Your Support

If you like this project, please ⭐ the repository!
