import os

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib_cache")

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def one_hot(y, class_count):
    result = np.zeros((len(y), class_count))
    result[np.arange(len(y)), y] = 1
    return result


class Activation:
    def __init__(self, name):
        self.name = name

    def forward(self, x):
        if self.name == "relu":
            return np.maximum(0, x)
        if self.name == "sigmoid":
            return 1 / (1 + np.exp(-x))
        if self.name == "tanh":
            return np.tanh(x)
        if self.name == "linear":
            return x
        raise ValueError("Неизвестная функция активации")

    def derivative(self, activated_x):
        if self.name == "relu":
            return (activated_x > 0).astype(float)
        if self.name == "sigmoid":
            return activated_x * (1 - activated_x)
        if self.name == "tanh":
            return 1 - activated_x ** 2
        if self.name == "linear":
            return np.ones_like(activated_x)
        raise ValueError("Неизвестная функция активации")


class DenseLayer:
    def __init__(self, input_size, output_size, activation, rng):
        limit = np.sqrt(6 / (input_size + output_size))
        self.weights = rng.uniform(-limit, limit, (input_size, output_size))
        self.bias = np.zeros((1, output_size))
        self.activation = Activation(activation)

    def forward(self, x):
        self.input = x
        self.z = x @ self.weights + self.bias
        self.output = self.activation.forward(self.z)
        return self.output

    def backward(self, grad_output, learning_rate):
        grad_z = grad_output * self.activation.derivative(self.output)
        grad_weights = self.input.T @ grad_z / len(self.input)
        grad_bias = np.mean(grad_z, axis=0, keepdims=True)
        grad_input = grad_z @ self.weights.T

        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias
        return grad_input


class NeuralNetwork:
    def __init__(self, layer_sizes, hidden_activation="relu", seed=RANDOM_STATE):
        rng = np.random.default_rng(seed)
        self.layers = []

        for i in range(len(layer_sizes) - 1):
            activation = hidden_activation if i < len(layer_sizes) - 2 else "linear"
            self.layers.append(DenseLayer(layer_sizes[i], layer_sizes[i + 1], activation, rng))

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict_proba(self, x):
        logits = self.forward(x)
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)

    def train(self, x_train, y_train, epochs=1200, learning_rate=0.05):
        y_one_hot = one_hot(y_train, 3)

        for _ in range(epochs):
            probabilities = self.predict_proba(x_train)

            # Производная softmax + cross entropy получается очень простой.
            grad = probabilities - y_one_hot

            for layer in reversed(self.layers):
                grad = layer.backward(grad, learning_rate)


def prepare_data():
    iris = load_iris()
    x = iris.data
    y = iris.target

    df = pd.DataFrame(x, columns=iris.feature_names)
    df["species"] = [iris.target_names[i] for i in y]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return iris, df, x_train, x_test, y_train, y_test


def save_pairplot(df):
    sns.set_theme(style="whitegrid")
    plot = sns.pairplot(df, hue="species", diag_kind="hist")
    plot.fig.suptitle("Попарные зависимости признаков Iris", y=1.02)
    plot.savefig("pairplot.png", dpi=160, bbox_inches="tight")
    plt.close(plot.fig)


def evaluate_model(layer_sizes, activation, x_train, x_test, y_train, y_test, seed):
    model = NeuralNetwork(layer_sizes, hidden_activation=activation, seed=seed)
    model.train(x_train, y_train)
    predictions = model.predict(x_test)
    return accuracy_score(y_test, predictions), model


def experiment_table(depth_name, build_layers, x_train, x_test, y_train, y_test):
    activations = ["relu", "sigmoid", "tanh"]
    activation_labels = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh"}
    neurons_list = [5, 10, 20]
    table = pd.DataFrame(index=["ReLU", "Sigmoid", "Tanh"], columns=neurons_list)
    best = {"accuracy": -1, "model": None, "activation": None, "neurons": None}

    for activation in activations:
        for neurons in neurons_list:
            scores = []
            models = []

            # Несколько запусков нужны, потому что веса в начале случайные.
            for seed in range(5):
                layers = build_layers(neurons)
                score, model = evaluate_model(
                    layers,
                    activation,
                    x_train,
                    x_test,
                    y_train,
                    y_test,
                    seed=RANDOM_STATE + seed,
                )
                scores.append(score)
                models.append(model)

            mean_score = float(np.mean(scores))
            table.loc[activation_labels[activation], neurons] = round(mean_score, 3)

            current_best_index = int(np.argmax(scores))
            if scores[current_best_index] > best["accuracy"]:
                best = {
                    "accuracy": scores[current_best_index],
                    "model": models[current_best_index],
                    "activation": activation,
                    "neurons": neurons,
                    "depth": depth_name,
                }

    print(f"\n{depth_name}")
    print(table)
    return table, best


def save_confusion_matrix(model, x_test, y_test, target_names):
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Настоящий класс")
    plt.title("Матрица ошибок лучшей модели")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=160)
    plt.close()

    return matrix


def save_results_report(one_layer_score, two_layer_table, three_layer_table, best_model, matrix):
    text = f"""# Результаты лабораторной работы

## Однослойный персептрон

Точность: `{one_layer_score:.3f}`

## Двухслойный персептрон

{two_layer_table.to_markdown()}

## Трехслойный персептрон

{three_layer_table.to_markdown()}

## Лучшая модель

- Функция активации: `{best_model["activation"]}`
- Нейронов в скрытом слое: `{best_model["neurons"]}`
- Тип модели: `{best_model["depth"]}`
- Точность: `{best_model["accuracy"]:.3f}`

## Матрица ошибок

```text
{matrix}
```
"""

    with open("results.md", "w", encoding="utf-8") as file:
        file.write(text)


def main():
    iris, df, x_train, x_test, y_train, y_test = prepare_data()

    print("Датасет Iris загружен.")
    print(f"Всего объектов: {len(df)}")
    print(f"Обучающая выборка: {len(x_train)} объектов")
    print(f"Тестовая выборка: {len(x_test)} объектов")

    save_pairplot(df)
    print("\nГрафик pairplot сохранен в файл pairplot.png")
    print("По графикам видно, что Iris setosa хорошо отделяется от двух других классов.")

    score, one_layer_model = evaluate_model(
        [4, 3],
        "linear",
        x_train,
        x_test,
        y_train,
        y_test,
        seed=RANDOM_STATE,
    )
    print(f"\nОднослойный персептрон, точность: {score:.3f}")

    two_layer_table, best_two_layer = experiment_table(
        "Двухслойный персептрон",
        lambda neurons: [4, neurons, 3],
        x_train,
        x_test,
        y_train,
        y_test,
    )

    three_layer_table, best_three_layer = experiment_table(
        "Трехслойный персептрон",
        lambda neurons: [4, neurons, neurons, 3],
        x_train,
        x_test,
        y_train,
        y_test,
    )

    best_model = best_two_layer
    if best_three_layer["accuracy"] > best_model["accuracy"]:
        best_model = best_three_layer

    matrix = save_confusion_matrix(best_model["model"], x_test, y_test, iris.target_names)
    save_results_report(score, two_layer_table, three_layer_table, best_model, matrix)

    print("\nЛучшая модель:")
    print(f"Тип модели: {best_model['depth']}")
    print(f"Функция активации: {best_model['activation']}")
    print(f"Нейронов в скрытом слое: {best_model['neurons']}")
    print(f"Точность: {best_model['accuracy']:.3f}")
    print("\nМатрица ошибок:")
    print(matrix)
    print("\nМатрица ошибок сохранена в файл confusion_matrix.png")
    print("Таблицы и итог сохранены в файл results.md")


if __name__ == "__main__":
    main()
