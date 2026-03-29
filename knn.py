#!/usr/bin/env python3
"""KNN — k-nearest neighbors classification and regression."""
import math, sys
from collections import Counter

class KNN:
    def __init__(self, k=3):
        self.k = k; self.X = []; self.y = []
    def fit(self, X, y): self.X = X; self.y = y
    def _distance(self, a, b): return math.sqrt(sum((ai-bi)**2 for ai, bi in zip(a, b)))
    def predict(self, x):
        dists = [(self._distance(x, xi), yi) for xi, yi in zip(self.X, self.y)]
        dists.sort(key=lambda d: d[0])
        neighbors = [d[1] for d in dists[:self.k]]
        return Counter(neighbors).most_common(1)[0][0]
    def predict_proba(self, x):
        dists = [(self._distance(x, xi), yi) for xi, yi in zip(self.X, self.y)]
        dists.sort(); neighbors = [d[1] for d in dists[:self.k]]
        counts = Counter(neighbors)
        return {c: n/self.k for c, n in counts.items()}

if __name__ == "__main__":
    import random; random.seed(42)
    X, y = [], []
    for _ in range(50):
        X.append([random.gauss(0, 1), random.gauss(0, 1)]); y.append("A")
        X.append([random.gauss(3, 1), random.gauss(3, 1)]); y.append("B")
    knn = KNN(k=5); knn.fit(X[:80], y[:80])
    correct = sum(1 for xi, yi in zip(X[80:], y[80:]) if knn.predict(xi) == yi)
    print(f"KNN (k=5): {correct}/{len(X[80:])} correct ({correct*100//len(X[80:])}%)")
    test = [1.5, 1.5]
    print(f"\nPredict {test}: {knn.predict(test)}")
    print(f"Probabilities: {knn.predict_proba(test)}")
