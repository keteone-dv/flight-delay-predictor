"""
train.py
--------
Trains the neural network on final_flights_fixed.csv and saves the
trained model (weights + carrier dict + airport lookup + route distances)
to model.json.

Origin and Dest are no longer one-hot encoded (removed per refactor).
Input size is now exactly 22 neurons.

Run once:
    python train.py
"""

import sys
import io
import random
import json
import matplotlib.pyplot as plt

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import neural_net
from neural_net import (
    make, forward, iterate,
    build_dictionaries, translate, compute_input_size
)

# -- Config -------------------------------------------------------------------
FILE_PATH     = "final_flights_fixed.csv"   # adjust path if needed
MODEL_PATH    = "model.json"

HIDDEN_SIZE   = 12
EPOCHS        = 100
TRAIN_SIZE    = 800
TEST_SIZE     = 200
LEARNING_RATE = 0.01
EXCLUDE_ATTRS = []                           # leave empty to use all 22 features
# -----------------------------------------------------------------------------


def build_sets(file_path, carrier_dict, airport_lookup,
               train_size, test_size, exclude_attrs):
    """Reads the raw CSV, applies the transformation, 
    and splits the data into training and testing subsets, 
     ensuring the model never "sees" the test data during training."""
    patterns = []
    with open(file_path, 'r') as f:
        lines = f.readlines()[1:]

    for line in lines:
        values = line.strip().split(',')
        if len(values) < 16:
            continue
        # Weather risks read from CSV columns 13 and 14 during training
        origin_weather = int(values[13])
        dest_weather   = int(values[14])
        pattern = translate(values, carrier_dict, airport_lookup,
                            origin_weather, dest_weather,
                            exclude_attrs=exclude_attrs)
        patterns.append(pattern)

    random.shuffle(patterns)
    return patterns[:train_size], patterns[train_size:train_size + test_size]


def get_predicted_class(output_vector):
    """Interprets the output vector of the neural network and 
    converts the continuous probability values into a discrete class (0 or 1)."""
    return 0 if output_vector[0] > output_vector[1] else 1


def evaluate(net, dataset):
    """Calculates key performance indicators (Accuracy, Precision, Recall, F1-Score) 
    by comparing the model's output against actual ground truth labels."""
    TP = TN = FP = FN = 0
    for pattern in dataset:
        forward(net, pattern[0])
        pred  = get_predicted_class(net['y'])
        truth = pattern[1]
        if   pred == 1 and truth == 1: TP += 1
        elif pred == 0 and truth == 0: TN += 1
        elif pred == 1 and truth == 0: FP += 1
        elif pred == 0 and truth == 1: FN += 1

    total     = TP + TN + FP + FN
    accuracy  = (TP + TN) / total if total else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    recall    = TP / (TP + FN) if (TP + FN) else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "TP": TP, "TN": TN, "FP": FP, "FN": FN}


def plot_metrics(history):
    """Visualizes the training progress using matplotlib, 
    helping to identify if the model is converging or overfitting over the defined epochs."""
    epochs = range(1, len(history) + 1)
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, [m['accuracy']  for m in history], label='Accuracy',  linewidth=2)
    plt.plot(epochs, [m['precision'] for m in history], label='Precision', linewidth=2)
    plt.plot(epochs, [m['recall']    for m in history], label='Recall',    linewidth=2)
    plt.plot(epochs, [m['f1']        for m in history], label='F1-Score',  linewidth=2)
    plt.xlabel('Epoch'); plt.ylabel('Value')
    plt.title(f'Training Progress  (hidden={HIDDEN_SIZE}, lr={LEARNING_RATE})', fontweight='bold')
    plt.legend(); plt.grid(True, alpha=0.3); plt.ylim(0, 1)
    plt.tight_layout(); plt.show()


def save_model(net, carrier_dict, airport_lookup, route_distances,
               exclude_attrs, path):
    """Serialise everything needed for prediction into a single JSON file."""
    model = {
        "nx": net['nx'],
        "nz": net['nz'],
        "ny": net['ny'],
        "wzx": net['wzx'],
        "wyz": net['wyz'],
        "carrier_dict":    carrier_dict,
        "airport_lookup":  airport_lookup,
        "route_distances": route_distances,
        "exclude_attrs":   exclude_attrs
    }
    with open(path, 'w') as f:
        json.dump(model, f, indent=2)
    print(f"\n[OK] Model saved to '{path}'")


def main():
    # backward() in neural_net reads neural_net.alpha, so the learning rate
    # has to be set on that module; a global in this file has no effect.
    neural_net.alpha = LEARNING_RATE

    print("=" * 60)
    print("  FLIGHT DELAY NEURAL NETWORK - TRAINING")
    print("=" * 60)
    print(f"  Dataset      : {FILE_PATH}")
    print(f"  Hidden size  : {HIDDEN_SIZE}")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Train/Test   : {TRAIN_SIZE} / {TEST_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print("=" * 60)

    # 1. Build carrier dict, airport lookup, route distances
    carrier_dict, airport_lookup, route_distances = \
        build_dictionaries(FILE_PATH)
    print(f"\nCarriers      : {len(carrier_dict)}")
    print(f"Airport lookup: {len(airport_lookup)} airports")
    print(f"Route lookup  : {len(route_distances)} routes")

    # 2. Build datasets
    training_set, test_set = build_sets(
        FILE_PATH, carrier_dict, airport_lookup,
        TRAIN_SIZE, TEST_SIZE, EXCLUDE_ATTRS
    )
    print(f"Training set  : {len(training_set)} patterns")
    print(f"Test set      : {len(test_set)} patterns")

    # 3. Create network ? verify 22 input neurons
    input_size = compute_input_size(carrier_dict, EXCLUDE_ATTRS)
    print(f"Input neurons : {input_size}  (expected: 22)")
    assert input_size == 22, f"Neuron count mismatch! Got {input_size}, expected 22."
    net = make(input_size, HIDDEN_SIZE, 2)

    # 4. Train
    print("\nTraining...\n")
    history = []
    for epoch in range(EPOCHS):
        random.shuffle(training_set)
        for pattern in training_set:
            iterate(net, pattern[0], pattern[2])

        metrics = evaluate(net, test_set)
        history.append(metrics)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:>3}/{EPOCHS}  |  "
                  f"Accuracy: {metrics['accuracy']:.4f}  |  "
                  f"F1: {metrics['f1']:.4f}")

    # 5. Final evaluation
    final = evaluate(net, test_set)
    print("\n" + "=" * 60)
    print("  FINAL RESULTS ON TEST SET")
    print("=" * 60)
    print(f"  Accuracy  : {final['accuracy']:.4f}")
    print(f"  Precision : {final['precision']:.4f}")
    print(f"  Recall    : {final['recall']:.4f}")
    print(f"  F1-Score  : {final['f1']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TP={final['TP']}  FP={final['FP']}")
    print(f"    FN={final['FN']}  TN={final['TN']}")
    print("=" * 60)

    # 6. Save model
    save_model(net, carrier_dict, airport_lookup, route_distances,
               EXCLUDE_ATTRS, MODEL_PATH)

    # 7. Plot
    plot_metrics(history)


if __name__ == "__main__":
    main()
