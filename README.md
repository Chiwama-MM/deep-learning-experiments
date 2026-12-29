# Deep learning experiments

Small, self-contained notebooks on how neural networks behave: from a single threshold neuron to regularised text classifiers, grid-searched hyperparameters and image augmentation. Each notebook asks one question and keeps its saved outputs, so you can read the results on GitHub without running anything.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/optimiser-comparison-dark.png">
  <img alt="Bar chart of mean 5-fold cross-validated accuracy by optimiser on the wine-quality MLP: Adam 71.0%, RMSprop 71.0%, Nadam 69.0%, Adamax 65.9%, SGD 62.9%, Adagrad 55.0%, Adadelta 50.8%" src="docs/images/optimiser-comparison-light.png" width="100%">
</picture>

## Notebooks

| Topic | Notebook | What it shows | Key technique |
| --- | --- | --- | --- |
| Neural network basics | [mcp-neuron-and-perceptron](neural-network-basics/mcp-neuron-and-perceptron.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chiwama-MM/deep-learning-experiments/blob/main/neural-network-basics/mcp-neuron-and-perceptron.ipynb) | Logic gates from a threshold neuron, then how a bias can hold a neuron permanently on | NumPy dot products, thresholds, bias |
| Classification and metrics | [evaluation-metrics](classification-and-metrics/evaluation-metrics.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chiwama-MM/deep-learning-experiments/blob/main/classification-and-metrics/evaluation-metrics.ipynb) | Accuracy, precision, recall, specificity and F1 worked out by hand and checked against scikit-learn | Confusion matrix |
| Classification and metrics | [wine-quality-mlp](classification-and-metrics/wine-quality-mlp.ipynb) | A one-hidden-layer Keras network that labels red wines good or bad | Keras `Sequential`, train/test split |
| Text classification | [reuters-topic-classification](text-classification-reuters/reuters-topic-classification.ipynb) | 46-topic newswire classifier; bottleneck, dropout, batch norm and L2 compared, then seven activation functions ([findings](text-classification-reuters/findings.md)) | Bag-of-words MLP, regularisation |
| Hyperparameter optimisation | [wine-mlp-grid-search](hyperparameter-optimisation/wine-mlp-grid-search.ipynb) | Searches activation, optimiser and width for the wine network | `GridSearchCV` with 5-fold CV |
| Image augmentation | [keras-augmentation-flowers](image-augmentation/keras-augmentation-flowers.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chiwama-MM/deep-learning-experiments/blob/main/image-augmentation/keras-augmentation-flowers.ipynb) | Keras preprocessing layers and `tf.image` pipelines feeding a small CNN on tf_flowers | Random flip, rotation, crop, brightness |
| Image augmentation | [augmentation-ops-single-image](image-augmentation/augmentation-ops-single-image.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chiwama-MM/deep-learning-experiments/blob/main/image-augmentation/augmentation-ops-single-image.ipynb) | Each `tf.image` operation applied to one photo, so its effect is visible | `tf.image` ops |

Notebooks without a Colab badge use Keras 2 APIs that current Colab no longer ships; run them locally (see below).

## Results worth a look

**Optimiser choice mattered more than anything else on the wine data.** With the network fixed at 32 ReLU units and 50 epochs, Adam and RMSprop reached 71.0% cross-validated accuracy against 62.9% for plain SGD. The widest search (activation × optimiser × width, 56 configurations) topped out at 72.8% with tanh, Nadam and 64 units, so most of the gain came from the optimiser alone.

**On Reuters, regularisation beat activation tuning.** Dropout at 0.2 lifted final validation accuracy from 77.3% to 78.9%. Swapping ReLU for six other activations moved validation accuracy by about two points at most; ELU scored best on the test set at 79.8%, with Swish and SELU within one point.

| Reuters variant | Final validation accuracy |
| --- | --- |
| Baseline, 64-64 ReLU | 77.3% |
| Bottleneck, 4-4 ReLU | 66.4% |
| Dropout 0.2 | 78.9% |
| Dropout 0.5 | 76.0% |
| Batch normalisation | 76.4% |
| Batch normalisation + L2 | 75.2% |

Variants ran for different numbers of epochs (120 to 240), so treat this as indicative, not a controlled comparison.

## Run it

The notebooks were run with Python 3.10 and TensorFlow 2.10. `wine-mlp-grid-search` needs that version because it uses `keras.wrappers.scikit_learn`, which later releases removed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Repository layout

```
neural-network-basics/        threshold neuron and perceptron
classification-and-metrics/   metrics by hand, first Keras MLP
text-classification-reuters/  Reuters notebook and activation findings
hyperparameter-optimisation/  grid search over the wine MLP
image-augmentation/           tf_flowers pipeline, single-image ops, photo
data/wine.csv                 shared by the two wine notebooks
docs/images/                  README chart
```

## Limitations

- Each configuration was trained once, so differences of a point or two are within run-to-run noise.
- The baseline wine models were fitted on all rows before the hold-out split, so their hold-out accuracies (66.0% and 67.7%) are optimistic. The grid-search figures use cross-validation on the training split only.
- The augmentation models trained for five epochs on CPU; the 0.66 test accuracy reflects the short run, not the method.

## Data and credits

- **Wine quality:** UCI Machine Learning Repository, Cortez et al. (2009), red-wine subset binarised into good/bad by N. Bhat on Kaggle ("Wine Quality Classification", 2020).
- **Reuters newswires:** Reuters-21578 via `keras.datasets.reuters`. The baseline follows Chollet, *Deep Learning with Python* (2nd ed., 2021), section 4.2.
- **tf_flowers:** TensorFlow Datasets. `keras-augmentation-flowers` is adapted from the TensorFlow ["Data augmentation"](https://www.tensorflow.org/tutorials/images/data_augmentation) tutorial (Apache 2.0); the licence header is kept in the notebook.
- **Grid search:** the `GridSearchCV` pattern follows Jason Brownlee's Machine Learning Mastery guide to grid-searching Keras hyperparameters.
- **Photo:** `image-augmentation/coffee-cup.jpg` is a photo by Jamie Marriott on Unsplash, used under the [Unsplash Licence](https://unsplash.com/license).
- Notebooks marked "exercise" in their first cell started from provided teaching notebooks; the first cell of each says which parts are mine.

## Licence

Code is released under the MIT licence. See [LICENSE](LICENSE). Dataset and tutorial licences are listed above.
