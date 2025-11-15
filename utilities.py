import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_classifier(classifier, X, y, title):
    # визначення мінімальних і максимальних значень, що розглядаються
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    # крок сітки
    step_size = 0.01

    # визначення сітки
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step_size),
                         np.arange(y_min, y_max, step_size))

    # оцінка значення в кожній точці сітки
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # кольори
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

    # контурні області
    plt.figure()
    plt.contourf(xx, yy, Z, cmap=cmap_light)

    # нанесення точок даних
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolors='black', s=75)

    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
