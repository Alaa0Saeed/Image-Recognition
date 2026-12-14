# Fashion Image Recognition

A deep-learning notebook for classifying fashion product images into clothing article types using transfer learning with **MobileNetV2**.

## Project overview

This project explores an image-classification workflow using the Fashion Product Images (Small) dataset from Kaggle. It loads product metadata and images, filters the data to selected apparel categories, trains a multi-class image classifier, and evaluates its predictions.

The notebook also contains an initial Flask API example intended to accept an uploaded image and return a predicted clothing label. That API section is a draft and needs completion before it can be run as a working service.

## Dataset

- **Source:** [Fashion Product Images (Small) – Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
- The notebook downloads the dataset using the Kaggle API.
- It reads `styles.csv` and uses image metadata such as `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, and `usage`.
- The notebook filters the data to `Apparel`, then to the `Topwear`, `Bottomwear`, and `Dress` subcategories, and selects a list of clothing article types.

You must have Kaggle API credentials (`kaggle.json`) to download the dataset through the notebook. **Never commit `kaggle.json` or any API token to GitHub.** Configure your Kaggle credentials privately in your runtime instead.

## Model and training workflow

1. Load the dataset metadata and image files.
2. Remove records whose image files are missing.
3. Split the available data into training and validation sets using a stratified split (80% training / 20% validation in the notebook).
4. Resize images to **224 × 224** and use image generators. Training images use horizontal flipping; both generators rescale pixel values by `1/255`.
5. Load **MobileNetV2** with ImageNet weights and `include_top=False`; freeze its pretrained base.
6. Add Global Average Pooling, Dropout (0.3), and a Softmax output layer for the clothing classes.
7. Train with SGD (learning rate `0.001`, momentum `0.9`), categorical cross-entropy, class weights, Early Stopping, and ReduceLROnPlateau.
8. Evaluate using accuracy, weighted precision, weighted recall, weighted F1-score, and a confusion matrix.

## Technologies

- Python
- Jupyter Notebook / Google Colab
- TensorFlow and Keras
- MobileNetV2 (transfer learning)
- OpenCV and Pillow
- NumPy and Pandas
- Matplotlib
- Scikit-learn
- Kaggle API
- Flask (prototype code included in the notebook)

## Run the notebook

The notebook was prepared for **Google Colab** and includes Colab-specific upload and Kaggle download commands.

1. Download or clone this repository.
2. Open `Image_Recognition.ipynb` in Google Colab.
3. In Kaggle, create an API token and obtain your `kaggle.json` file.
4. Upload `kaggle.json` privately to the Colab runtime when prompted. Do not add it to this repository.
5. Run the notebook cells in order. The dataset is downloaded and extracted by the notebook.

### Local environment (optional)

Install the Python packages listed in `requirements.txt`. You will still need to configure Kaggle credentials and adjust any Google Colab-specific cells before running locally.

## Repository structure

```text
Image-Recognition/
├── Image_Recognition.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Notes and limitations

- The notebook's validation metrics depend on the dataset files, selected classes, and training run; no fixed accuracy is claimed here.
- The Flask example at the end is not yet a complete, verified API: the predicted label variable is not defined in that cell, and class-name mapping and error handling still need to be added.
- The notebook includes an introductory explanation of visually similar product recommendations with K-Nearest Neighbors (KNN), but the supplied cells do not show a complete implemented KNN recommendation pipeline.
- The saved model files and dataset images are generated/downloaded artifacts and are not included in this repository by default.

## Security

Do not upload credentials, private keys, personal access tokens, or `kaggle.json` to GitHub.
