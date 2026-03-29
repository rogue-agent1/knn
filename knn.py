#!/usr/bin/env python3
"""knn - K-Nearest Neighbors classifier and regressor."""
import sys, math
from collections import Counter

def euclidean_dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def manhattan_dist(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))

class KNN:
    def __init__(self, k=3, metric="euclidean"):
        self.k = k
        self.metric = euclidean_dist if metric == "euclidean" else manhattan_dist
        self.X = []
        self.y = []

    def fit(self, X, y):
        self.X = list(X)
        self.y = list(y)

    def _neighbors(self, point):
        dists = [(self.metric(point, x), label) for x, label in zip(self.X, self.y)]
        dists.sort(key=lambda d: d[0])
        return dists[:self.k]

    def predict(self, point):
        neighbors = self._neighbors(point)
        labels = [label for _, label in neighbors]
        return Counter(labels).most_common(1)[0][0]

    def predict_proba(self, point):
        neighbors = self._neighbors(point)
        labels = [label for _, label in neighbors]
        counts = Counter(labels)
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def predict_regression(self, point):
        neighbors = self._neighbors(point)
        return sum(v for _, v in neighbors) / len(neighbors)

def test():
    X = [[0,0],[1,0],[0,1],[5,5],[6,5],[5,6]]
    y = ["A","A","A","B","B","B"]
    knn = KNN(k=3)
    knn.fit(X, y)
    assert knn.predict([0.5, 0.5]) == "A"
    assert knn.predict([5.5, 5.5]) == "B"
    proba = knn.predict_proba([0.5, 0.5])
    assert proba["A"] == 1.0
    X2 = [[1],[2],[3],[4],[5]]
    y2 = [2, 4, 6, 8, 10]
    knn2 = KNN(k=2)
    knn2.fit(X2, y2)
    pred = knn2.predict_regression([2.5])
    assert abs(pred - 5.0) < 0.01
    knn3 = KNN(k=3, metric="manhattan")
    knn3.fit(X, y)
    assert knn3.predict([0, 0]) == "A"
    print("All tests passed!")

if __name__ == "__main__":
    test() if "--test" in sys.argv else print("knn: K-Nearest Neighbors. Use --test")
