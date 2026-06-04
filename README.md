This is the Kaggle link where the training and testing datasets are available.
Dataset Link: [https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification]

About Project :
## What I Have Used in This Project

In `main.ipynb`, I used Python, TensorFlow/Keras, NumPy, Matplotlib, and Scikit-learn to build and train a CNN model for food freshness detection.

The dataset is divided into training and testing folders. I used `ImageDataGenerator` for image preprocessing, rescaling, data augmentation, and validation split.

The CNN model is built using `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense`, and `Dropout` layers.
The model is compiled using the Adam optimizer and categorical cross-entropy loss.

I trained the model for fruit image classification and evaluated it using accuracy, loss graphs, classification report, and confusion matrix.

The trained model is saved as `food_freshness_model.h5`, and the class labels are saved in `class_names.json`.

In `app.py`, I used Streamlit to create a frontend web application where users can upload a fruit image and get the prediction result.
The app loads the trained CNN model, preprocesses the uploaded image, predicts whether the fruit is fresh or rotten, 
and displays the predicted class with confidence score.
