# Which features does the untuned CatBoost use most? (clean data)
# Run it from the notebooks/ folder. It saves feature_importance.png next to the notebooks.
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

clean = pd.read_csv("../data/train_clean.csv.gz")                           # the cleaned cars
X = clean.drop(columns=["price", "log_price", "posting_date"])              # never give the model the price
y = clean["price"]
text_cols = X.select_dtypes(exclude="number").columns.tolist()              # columns with words
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1,       # same model as the raw vs clean test
                          random_seed=42, verbose=0, cat_features=text_cols)
model.fit(X_train, y_train)
print("R2 on the test cars:", round(model.score(X_test, y_test), 4))

importance = pd.Series(model.get_feature_importance(), index=X.columns).sort_values(ascending=False)
print(importance.round(1))                                                  # all features add up to 100%

top = importance.head(8)[::-1]                                              # top 8, biggest at the top of the chart
plt.rcParams.update({"font.size": 11, "text.color": "#191919"})
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(top.index, top, color="#257de0", height=0.6)
ax.bar_label(bars, [f"{v:.1f}%" for v in top], padding=5)                   # write the value next to each bar
ax.xaxis.set_visible(False)
ax.tick_params(axis="y", length=0)
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_xlim(0, top.max() * 1.12)
ax.set_title("Top 8 features by importance (untuned CatBoost, clean data)", loc="left", fontweight="bold", fontsize=13, x=-0.13)
fig.tight_layout()
fig.savefig("feature_importance.png", dpi=200, facecolor="white")
