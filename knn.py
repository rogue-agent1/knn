#!/usr/bin/env python3
"""K-nearest neighbors classifier and regressor from scratch."""
import sys, math, csv, random
from collections import Counter

def euclidean(a, b): return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))
def manhattan(a, b): return sum(abs(x-y) for x, y in zip(a, b))

class KNN:
    def __init__(self, k=3, metric="euclidean", mode="classify"):
        self.k = k; self.metric = {"euclidean": euclidean, "manhattan": manhattan}[metric]
        self.mode = mode; self.X = []; self.y = []

    def fit(self, X, y): self.X = X; self.y = y

    def predict(self, x):
        dists = [(self.metric(x, xi), yi) for xi, yi in zip(self.X, self.y)]
        dists.sort(key=lambda t: t[0])
        neighbors = dists[:self.k]
        if self.mode == "classify":
            votes = Counter(label for _, label in neighbors)
            return votes.most_common(1)[0][0]
        else:
            return sum(v for _, v in neighbors) / self.k

    def score(self, X, y):
        correct = sum(1 for xi, yi in zip(X, y) if self.predict(xi) == yi)
        return correct / len(y)

def demo():
    print("=== KNN Classification Demo ===")
    random.seed(42)
    X = [[random.gauss(cx, 1), random.gauss(cy, 1)] for cx, cy in [(0,0),(4,4),(0,4)] for _ in range(30)]
    y = [c for c in ["A","B","C"] for _ in range(30)]
    idx = list(range(len(y))); random.shuffle(idx)
    X = [X[i] for i in idx]; y = [y[i] for i in idx]
    split = int(len(y) * 0.8)
    for k in [1, 3, 5, 7]:
        knn = KNN(k=k); knn.fit(X[:split], y[:split])
        acc = knn.score(X[split:], y[split:])
        print(f"  k={k}: accuracy={acc*100:.1f}%")

def main():
    import argparse
    p = argparse.ArgumentParser(description="K-nearest neighbors")
    p.add_argument("file", nargs="?"); p.add_argument("-k", type=int, default=3)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo or not args.file: demo(); return
    with open(args.file) as f:
        reader = csv.reader(f); next(reader)
        data = list(reader)
    X = [[float(v) for v in row[:-1]] for row in data]; y = [row[-1] for row in data]
    knn = KNN(k=args.k); knn.fit(X, y)
    acc = knn.score(X, y)
    print(f"Training accuracy (k={args.k}): {acc*100:.1f}%")

if __name__ == "__main__": main()
