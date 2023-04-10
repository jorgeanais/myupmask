import numpy.typing as npt
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns


def print_classification_report(
    probs: npt.ArrayLike,
    df: pd.DataFrame,
) -> None:
    """
    Generate a classification report for the given true and predicted labels.
    """

    df["prob"] = list(probs)
    df["predicted_label"] = df["prob"].apply(lambda x: 1 if x > 0.7 else 0)

    df.to_csv("results.csv")


    # print(classification_report(df["label"], df["predicted_label"]))
    # print(confusion_matrix(df["label"], df["predicted_label"]))

    my_dpi = 100
    plt.figure(figsize=(1920/my_dpi, 1080/my_dpi), dpi=my_dpi)
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=df, x="l", y="b", hue="prob", alpha=0.5)
    plt.subplot(1, 2, 2)
    sns.scatterplot(data=df, x="pmra", y="pmdec", hue="prob", alpha=0.5)
    plt.savefig("results.png")