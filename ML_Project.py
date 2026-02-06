import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

np.random.seed(42)


class KMeansScratch:

    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None
        self.wcss_history = []

    def initialize_centroids(self, X):
        random_ids = np.random.choice(len(X), self.k, replace=False)
        return X[random_ids]

    def assign_clusters(self, X, centroids):
        distances = np.linalg.norm(X[:, None] - centroids, axis=2)
        return np.argmin(distances, axis=1)

    def update_centroids(self, X, labels):
        new_centroids = []
        for i in range(self.k):
            points = X[labels == i]
            new_centroids.append(points.mean(axis=0))
        return np.array(new_centroids)

    def compute_wcss(self, X, labels, centroids):
        wcss = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            wcss += np.sum((cluster_points - centroids[i]) ** 2)
        return wcss

    def fit(self, X):
        self.centroids = self.initialize_centroids(X)

        for i in range(self.max_iters):
            labels = self.assign_clusters(X, self.centroids)
            new_centroids = self.update_centroids(X, labels)

            wcss = self.compute_wcss(X, labels, new_centroids)
            self.wcss_history.append(wcss)

            shift = np.linalg.norm(self.centroids - new_centroids)

            self.centroids = new_centroids
            self.labels = labels

            print(f"Iteration {i+1} | WCSS = {wcss:.2f}")

            if shift < self.tol:
                print("Converged!")
                break

        return self


X, y_true = make_blobs(
    n_samples=400,
    centers=4,
    cluster_std=1.5,
    random_state=42
)

print("Dataset shape:", X.shape)

k = 4
model = KMeansScratch(k=k)
model.fit(X)

labels = model.labels
centroids = model.centroids


plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=300)
plt.title("Final Clusters (Scratch K-Means)")
plt.show()


plt.figure()
plt.plot(model.wcss_history, marker='o')
plt.title("WCSS per Iteration")
plt.xlabel("Iteration")
plt.ylabel("WCSS")
plt.show()


wcss_values = []
k_range = range(1, 11)

for k in k_range:
    km = KMeansScratch(k=k)
    km.fit(X)
    wcss_values.append(km.wcss_history[-1])

plt.figure()
plt.plot(k_range, wcss_values, marker='o')
plt.xlabel("K")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

optimal_k = k_range[np.argmin(np.diff(wcss_values, 2)) + 1]
print("Estimated Optimal K:", optimal_k)


print("\n========== SUMMARY ==========")
print("K-Means implemented fully using NumPy.")
print("WCSS decreases every iteration until convergence.")
print("Elbow plot used to determine optimal clusters.")
print("Visualization shows clear cluster separation.")
print("Algorithm successfully grouped similar data points.")
