# Deep Learning Image and Sequence Models

This project explores several deep learning architectures using TensorFlow/Keras, including convolutional neural networks for image classification, recurrent models for sequence-based classification, CNN vs RNN comparison on MNIST, and autoencoders for image reconstruction.

## Context and Motivation

Deep learning models can process different types of data depending on their architecture. Convolutional neural networks are effective for images because they capture local spatial patterns. Recurrent and LSTM-based models can process sequential representations, including image rows interpreted as time steps. Autoencoders learn compressed latent representations and use them to reconstruct input data.

## Objectives

1. Train a CNN model for CIFAR-10 image classification.
2. Train an LSTM/RNN-style model for MNIST sequence classification.
3. Compare CNN and RNN models on MNIST classification.
4. Train an autoencoder for CIFAR-10 image reconstruction.
5. Visualize training curves, evaluation metrics, confusion matrices, and reconstructed images.
6. Organize the experiments into a clean and reusable GitHub project.

## Datasets

The project uses CIFAR-10 for image classification and reconstruction, and MNIST for digit classification and CNN/RNN comparison. The datasets are loaded automatically from `tensorflow.keras.datasets` and are not committed to GitHub.

## Methodology

The workflow covers data loading using TensorFlow/Keras datasets, normalization, reshaping, CNN model construction, RNN/LSTM model construction, autoencoder architecture design, model training and validation, and evaluation using accuracy, loss, confusion matrices, and reconstruction examples. The comparison script also records model performance, training time, and number of parameters.

## Project Structure

```text
deep-learning-image-sequence-models/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
├── src/
│   └── dl_models/
├── scripts/
├── outputs/
│   ├── figures/
│   ├── models/
│   └── metrics/
└── docs/
```

The `notebooks/` directory preserves the academic experiments. The `src/dl_models/` package contains reusable code for data loading, preprocessing, model definitions, training, evaluation, and visualization. The `scripts/` directory provides runnable entry points for each experiment. Generated artifacts are written to `outputs/` and ignored by Git.

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python scripts/train_cnn_cifar10.py
python scripts/train_lstm_mnist.py
python scripts/compare_cnn_rnn_mnist.py
python scripts/train_autoencoder_cifar10.py
```

Each script uses a small default number of epochs for educational reproducibility. Use `--epochs` to run longer experiments.

## Expected Outputs

* Training curves in `outputs/figures/`
* Confusion matrices in `outputs/figures/`
* Reconstructed CIFAR-10 images in `outputs/figures/`
* Evaluation metrics in `outputs/metrics/`
* Optional saved models in `outputs/models/`

## Notebooks

The original experiments are preserved and organized in the `notebooks/` folder:

* `01_cnn_cifar10_classification.ipynb`
* `02_lstm_mnist_sequence_classification.ipynb`
* `03_cnn_vs_rnn_mnist_comparison.ipynb`
* `04_autoencoder_cifar10_reconstruction.ipynb`

## Limitations

The experiments are educational and may use limited epochs. Results may vary depending on hardware and random initialization. CNNs are more naturally suited for image tasks than RNNs applied to flattened or sequential image representations. The autoencoder is mainly used for reconstruction, not for classification. More advanced architectures could improve performance.

## Future Work

Future improvements may include:

1. Testing deeper CNN architectures such as VGG-like or ResNet-style models.
2. Adding dropout, batch normalization, and data augmentation.
3. Improving the RNN/LSTM setup for image sequences.
4. Testing convolutional autoencoders instead of dense autoencoders.
5. Adding model checkpointing and early stopping.
6. Evaluating models with more robust metrics and repeated experiments.
7. Extending the project to transfer learning on image datasets.

## Author

* Mustapha HARRACHI
