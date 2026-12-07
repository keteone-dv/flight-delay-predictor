# Flight Delay Predictor

A neural network written **from scratch in plain Python** — no NumPy, scikit-learn or PyTorch in the model — that predicts whether a US flight will be delayed. Forward pass, backpropagation and weight updates are all implemented by hand in `neural_net.py`.

## Results

Trained on 800 flights and tested on 200 unseen ones, averaged over 5 random train/test splits:

| Metric | Mean | Range |
|---|---|---|
| Accuracy | **72.8%** | 69.0–75.5% |
| Precision | 70.6% | 63.2–79.3% |
| Recall | 73.5% | 67.6–78.7% |
| F1-score | 71.8% | 65.9–74.1% |

For comparison, always predicting the more common class scores **53.4%** on the same test sets, so the network learns real signal from the features.

## The model

- **Architecture:** 22 inputs → 12 hidden neurons → 2 outputs (on time / delayed), sigmoid activations, bias as an extra input
- **Training:** online backpropagation, 100 epochs, learning rate 0.01, squared-error loss
- **Inputs (22):**
  - month, day of week, departure time, distance
  - origin and destination airport traffic (log scale), hub flag, Europe flag
  - weather risk at origin and destination (0–3)
  - airline, one-hot encoded over the 10 carriers in the data
- All numeric inputs are min-max scaled to 0–1.

## Data

`final_flights_fixed.csv` — 1,030 flights across 10 US airlines and 24 airports, 48.8% of them delayed.

## Files

| File | What it does |
|---|---|
| `neural_net.py` | The network: initialization, forward pass, backpropagation, feature encoding |
| `train.py` | Splits the data, trains, prints accuracy / precision / recall / F1 and the confusion matrix, plots the learning curves and saves `model.json` |
| `predict.py` | Interactive: asks for a flight's details and prints the delay probability |
| `run_batch_evaluation.py` | Scores a batch of flights with the saved model and writes a formatted Excel report |
| `model.json` | A trained model, ready for `predict.py` |

## Run it

```bash
pip install -r requirements.txt

python train.py      # train and save model.json
python predict.py    # predict a single flight
```

`run_batch_evaluation.py` saves its report to your Desktop.
