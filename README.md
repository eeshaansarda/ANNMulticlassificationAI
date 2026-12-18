# ANN Multi-class Classification

A feed-forward neural network for multi-class classification, built on the small `minet` Java library and compared against a linear baseline.

## 🎓 About

CS3105 (Artificial Intelligence) Practical 2, University of St Andrews, 2021. Solo project. The brief is in `CS3105-AI-P2-NeuralNetworks.pdf` and `CS3105-AI-P2-Briefing.pdf`; the write-up is [`report.pdf`](./report.pdf).

## 🧠 What it does

* Trains an ANN on 7-feature inputs with 3 output classes (Part 1 data) and reports test accuracy.
* **Part 1**: builds the network from a JSON settings file and compares it with a linear classifier (`settings/linear.json`, i.e. zero hidden layers).
* **Part 2**: tunes hyper-parameters to reach at least 70% test accuracy.
* **Part 3**: preprocesses a dataset with missing values and mixed scales (imputation and standardisation).
* **Part 4**: feature-importance analysis by retraining with each input feature removed in turn.

## ⚙️ How it works

* `minet` (bundled, with `jblas` for matrices and `json-simple` for settings, both in `src/lib`) provides layers (`Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax`), a cross-entropy loss and an SGD optimiser. `ANN.java` builds a `Sequential` model from the JSON settings.
* Chosen settings (`src/settings/Part2.json`): 1 hidden layer, 20 ReLU nodes, learning rate 0.1, batch size 128, up to 2000 epochs, early-stopping patience 100.
* Preprocessing replaces missing values (`99999`) with the feature mean, then standardises to z-scores. The training-set mean and standard deviation are reused on the test set.
* `P2MainPart4` retrains the network once per removed feature and compares the accuracy.

## 🏗️ Run it

Needs a JDK. From `src/`:

```bash
cd src
./build.sh     # compiles minet and the main classes
./run.sh       # runs Parts 1-4 with seed 123
```

Note that `build.sh` first deletes existing `.class` files (some compiled classes are committed). To run a single part:

```bash
java -cp "lib/*:minet:." P2Main data/Part1/train.txt data/Part1/test.txt 123 settings/Part2.json
java -cp "lib/*:minet:." P2Main data/Part3/train.txt data/Part3/test.txt 123 settings/Part2.json 1   # 1 = preprocess
java -cp "lib/*:minet:." P2MainPart4 data/Part1/train.txt data/Part1/test.txt 123 settings/Part2.json
```

The arguments are train file, test file, random seed, settings file and an optional preprocessing flag (Part 3).

## 📊 Results

Test accuracy as reported in the report:

| Experiment | Accuracy |
| --- | --- |
| Part 1, ANN vs linear baseline | 0.457 and 0.442 |
| Part 2, chosen settings | 0.738 |
| Part 3, without preprocessing | 0.331 |
| Part 3, with preprocessing | 0.672 |

Part 4 concluded that every feature matters, with feature 2 the least important and feature 4 the most. Charts are in `src/charts`:

* ![Accuracy vs index removed](./src/charts/chart.png)
* ![Accuracy vs index removed (bars)](./src/charts/chart(1).png)
* ![Accuracy difference vs index removed](./src/charts/chart(2).png)
* ![Accuracy difference vs index removed (bars)](./src/charts/chart(3).png)
