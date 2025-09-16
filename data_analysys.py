import pandas as pd

df = pd.read_csv("resultados_8puzzle.csv")
print(df.head())
print(df.columns)

summary = df.groupby(["algorithm", "heuristic"]).agg(
    time_mean=("time", "mean"),
    time_std=("time", "std"),
    cost_mean=("cost", "mean"),
    cost_std=("cost", "std"),
    expanded_mean=("expanded", "mean"),
    expanded_std=("expanded", "std"),
    solved_rate=("solved", "mean")
).reset_index()

summary["solved_rate"] = summary["solved_rate"] * 100
print(summary)


import matplotlib.pyplot as plt


for algo in df["algorithm"].unique():
    subset = summary[summary["algorithm"] == algo]
    plt.bar(subset["heuristic"], subset["time_mean"], yerr=subset["time_std"])
    plt.title(f"Tiempo promedio - {algo}")
    plt.ylabel("Segundos")
    plt.show()


for algo in df["algorithm"].unique():
    subset = summary[summary["algorithm"] == algo]
    plt.bar(subset["heuristic"], subset["cost_mean"], yerr=subset["cost_std"])
    plt.title(f"Longitud de solución - {algo}")
    plt.ylabel("Movimientos")
    plt.show()
from scipy.stats import wilcoxon

subset = df[(df["algorithm"]=="astar")]
times_h2 = subset[subset["heuristic"]=="h2_manhattan"]["time"]
times_h3 = subset[subset["heuristic"]=="h3_manhattan_lc"]["time"]

stat, p = wilcoxon(times_h2, times_h3)
print("Wilcoxon:", stat, p)
