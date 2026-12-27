# Machine learning notebooks

I use these exercises to connect the math I write on paper with the code I run in NumPy and scikit-learn. The fastest place to start is an eight-point regression problem. You can see every gradient update before moving on to larger datasets.

## Run the first example

From a virtual environment at the repository root, run

```bash
python -m pip install numpy matplotlib pandas scikit-learn jupyterlab
python "Supervised Learning/Linear_reg_scratch.py"
```

The script fits a line, prints its weight and bias, and plots the cost. For `x = 13`, the prediction should be about **126.90**. Try changing the learning rate and watch how the cost curve changes.

## Reading guide

| Topic | Start here | What to look for |
| --- | --- | --- |
| Linear regression | [NumPy](Supervised%20Learning/Linear_reg_scratch.py) · [scikit-learn](Supervised%20Learning/Linear_reg_scikitlearn.ipynb) | Compare the gradient updates with the library's `fit` and `predict` calls. The examples use different input data. |
| Classification | [Logistic regression](Supervised%20Learning/Lgistic_reg_scratch.py) | Follow the sigmoid function from a score to a probability. |
| Preprocessing | [One-hot encoding](OneHot_Encoding.ipynb) · [ColumnTransformer](ColumnTransformer.ipynb) | See how different columns become model inputs. |
| Pipelines | [Titanic](Machine%20learning%20pipeplines/Titanic_pipeline.ipynb) | Impute missing values, encode categories and fit a random forest in one pipeline. |
| Tree models | [Decision trees](Supervised%20Learning/Decision%20Trees/) · [Random forests](Supervised%20Learning/Random%20Forests/) · [XGBoost](Supervised%20Learning/XGBoost/) | Compare a single tree with two ways of combining trees. |
| Clustering | [K-means in NumPy](Unsupervised%20Learning/Kmeans_clustering_scratch.ipynb) | Assign six points to three clusters and update the centroids. |
| Neural networks | [One forward pass](Neural%20Networking/frwd_prop_scratch.py) · [Backpropagation](Neural%20Networking/NeuralNetwork_Scratch_numpy.ipynb) | Trace each neuron, then follow gradients through multiple layers. |

## Using the notebooks

Launch `python -m jupyterlab` from the root. Open a notebook in its own folder so that relative dataset paths resolve. The Titanic example includes its [CSV](Machine%20learning%20pipeplines/train%281%29.csv). The K-means example generates its inputs in the notebook.

The setup above covers the introductory examples. Some later exercises also import TensorFlow or XGBoost. For my image classifiers and Transformer, see the [deep learning project index](https://github.com/mynkaiml/Deep-Learning-Journey).
