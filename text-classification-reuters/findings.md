# Reuters: which activation function works best?

I kept the baseline architecture fixed (10,000 → 64 → 64 → 46, SGD with learning rate 0.05, batch size 512, 120 epochs) and swapped only the hidden-layer activation and its matching weight initialisation. ELU with He initialisation scored highest on the 3,369-article test set, but the top three were within one point of each other.

## Set-up

| Activation | Initialisation |
| --- | --- |
| ReLU (baseline) | Glorot uniform (Keras default) |
| LeakyReLU (α = 0.01) | He normal |
| ELU | He normal |
| Swish | He normal |
| GELU | He normal |
| tanh | Glorot normal |
| SELU | LeCun normal |

The initialisation choices follow Géron (2022): He for the ReLU family, Glorot for tanh, LeCun for SELU.

## Results

Test accuracy was measured for the three models that looked strongest on validation:

| Model | Test accuracy | Test loss |
| --- | --- | --- |
| ELU | 79.76% | 1.041 |
| Swish | 79.58% | 1.062 |
| SELU | 78.84% | 1.033 |

Validation accuracy at the final epoch (1,000 held-back training articles):

| Model | Final validation accuracy |
| --- | --- |
| Swish | 78.3% |
| ReLU (baseline) | 77.3% |
| SELU | 77.2% |
| LeakyReLU | 77.1% |
| tanh | 77.1% |
| ELU | 77.0% |
| GELU | 76.2% |

## What this shows

- The differences are small. On validation the seven activations span about two points, and on test the top three span less than one. One run per model cannot separate them reliably.
- tanh did not fail. It finished level with LeakyReLU on validation accuracy and had the lowest final validation loss of the seven.
- Every model overfits. Training accuracy reached 93–97% while validation stayed near 77%, so regularisation (dropout reached 78.9% validation accuracy earlier in the notebook) matters more than the choice of activation.
- SELU had the lowest test loss but the third-best test accuracy: its probabilities were better calibrated even though its top choice was right slightly less often.

## Next steps

- Repeat each configuration over several seeds and report the mean and spread.
- Combine the best activation with dropout and early stopping.
- Evaluate every variant on the test set, not only the top three.

## Reference

Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
