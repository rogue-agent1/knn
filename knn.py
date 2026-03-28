#!/usr/bin/env python3
"""K-Nearest Neighbors classifier from scratch."""
import sys, math, json
from collections import Counter

def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

def knn(train_x, train_y, query, k=3):
    dists = sorted(((distance(query, x), y) for x, y in zip(train_x, train_y)))
    neighbors = [y for _, y in dists[:k]]
    return Counter(neighbors).most_common(1)[0][0]

def accuracy(train_x, train_y, test_x, test_y, k=3):
    correct = sum(1 for x, y in zip(test_x, test_y) if knn(train_x, train_y, x, k) == y)
    return correct / len(test_y)

if __name__ == '__main__':
    if '--iris' in sys.argv:
        # Simple iris-like demo
        import random; random.seed(42)
        data = []
        for label, cx, cy in [('A', 1, 1), ('B', 5, 5), ('C', 1, 5)]:
            for _ in range(20):
                data.append(([cx+random.gauss(0,0.8), cy+random.gauss(0,0.8)], label))
        random.shuffle(data)
        train = data[:45]; test = data[45:]
        tx, ty = [d[0] for d in train], [d[1] for d in train]
        for k in [1, 3, 5, 7]:
            acc = accuracy(tx, ty, [d[0] for d in test], [d[1] for d in test], k)
            print(f"k={k}: accuracy={acc:.1%}")
        q = [3, 3]
        print(f"\nPredict {q}: {knn(tx, ty, q, 3)}")
    else:
        print("Usage: knn.py --iris")
