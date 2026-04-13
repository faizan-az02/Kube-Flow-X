import pandas as pd
import matplotlib.pyplot as plt

rf = pd.read_csv("metrics_rf.csv")
svm = pd.read_csv("metrics_svm_opt.csv")
nn = pd.read_csv("metrics_nn_opt.csv")

df = pd.concat([rf, svm, nn], ignore_index=True)

df["model"] = df["model"].replace({
    "rf": "Random Forest",
    "svm_opt": "SVM (Optimized)",
    "nn_opt": "NN (Optimized)"
})

print(df)

df.to_csv("final_results.csv", index=False)

df.set_index("model")[["accuracy", "precision", "recall", "f1_score"]].plot(kind="bar")
plt.title("Optimized Model Comparison")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png")