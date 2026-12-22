# Amazon Review Sentiment Analysis — Deep Learning

A notebook-based text-classification project that explores Amazon product reviews using tokenisation, sequence padding, and a bidirectional LSTM neural network.

## Project objective

Explore whether review text can be used to identify the sentiment expressed by a customer. The notebook uses the Amazon review `reviewText` field and the `overall` rating column.

## Dataset

- File expected by the notebook: `amazon_reviews.csv`
- Review text column: `reviewText`
- Rating column: `overall`
- The notebook renames these columns to `review_text` and `sentiment`.

The dataset is not included in every checkout of this repository. Provide the CSV at the path expected by the notebook before running it. Check the dataset's licence and terms before redistributing it.

## Intended workflow

1. Load and inspect the review data.
2. Prepare review text and rating labels.
3. Split examples into training and test subsets.
4. Tokenise the training text and convert reviews into padded integer sequences.
5. Build a neural network with an embedding layer and bidirectional LSTM layers.
6. Train the model and inspect training/validation loss and accuracy.
7. Test a sample review and inspect the model output.

## Current implementation caveat

The committed notebook label-encodes the original `overall` rating values, which are five rating classes, but its final layer uses one sigmoid output with binary cross-entropy and its sample prediction converts the result into Positive/Negative. These are inconsistent label and model configurations. As committed, the notebook should be treated as an experimental draft; its accuracy is not a reliable five-class rating metric, and the sample sentiment output should not be presented as a validated result.

For a valid five-class rating task, the model output and loss need to support five classes. For a binary sentiment task, the ratings must first be mapped to documented binary sentiment labels. No corrected performance figure is claimed in this README.

## Technology

- Python
- Pandas and NumPy
- TensorFlow / Keras
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Run the notebook

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install compatible versions of TensorFlow, Pandas, NumPy, Scikit-learn, and Matplotlib.
4. Place `amazon_reviews.csv` beside the notebook, or update the notebook's data path.
5. Open `Task 2.ipynb` and run the cells in order.

## Limitations

- The current notebook's target encoding and binary output/loss configuration must be reconciled before interpreting model metrics.
- The notebook uses a simple train/test split and does not document a separate validation strategy for final model selection.
- Review language, sarcasm, class imbalance, duplicate reviews, and rating-label noise can affect model performance.
- This is an educational deep-learning experiment, not a production review moderation or sentiment service.

## Author

Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
