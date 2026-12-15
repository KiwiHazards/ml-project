# Handwritten Digit Classifier

A machine learning project that looks at an image of a handwritten number and predicts which digit (0 to 9) it is.

This is Project #3 for our class. The goal is to build a complete ML pipeline: data preprocessing, model development, and deployment.

## Team

- Aarush Sharma
- Kruthik Ankam

## What It Does

You give the app a picture of a handwritten digit. The model guesses the number and shows how confident it is.

## Dataset

We use the MNIST dataset, which has 70,000 grayscale images of handwritten digits, each 28 by 28 pixels.

- 60,000 images for training
- 10,000 images for testing

## How It Works

1. **Preprocessing:** Load the images, scale the pixel values from 0-255 down to 0-1, and reshape them for the model.
2. **Model:** Train a small convolutional neural network (CNN) on the training set.
3. **Evaluation:** Test the model on the 10,000 test images and check accuracy and which digits it confuses most.
4. **Deployment:** Wrap the trained model in a simple Streamlit web app where you upload a digit image and get a prediction.

## Tools

- Python
- NumPy and Pandas
- TensorFlow / Keras
- Matplotlib
- Streamlit

## Project Structure

```
digit-classifier/
├── data/              # MNIST data (downloaded by the code)
├── notebooks/         # Exploration and experiments
├── src/
│   ├── clean_data.py       # Data cleaning and scaling
│   ├── select_features.py  # Feature selection and PCA
│   ├── train.py       # Model building and training
│   └── evaluate.py    # Accuracy and confusion matrix
├── app.py             # Streamlit web app
├── requirements.txt
└── README.md
```

## How to Run

Clone the repo and install the packages:

```
git clone <repo-link>
cd digit-classifier
pip install -r requirements.txt
```

Clean the data and select features (run these from the repo folder):

```
python src/clean_data.py
python src/select_features.py
```

Train the model:

```
python src/train.py
```

Start the app:

```
streamlit run app.py
```
