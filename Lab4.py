import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.spatial.distance


# A2 - Encoding
# GenAI tool used: ChatGPT
def label_encode(values):
    categories = sorted(set(values))
    mapping = {c: i for i, c in enumerate(categories)}
    return [mapping[v] for v in values], mapping


def one_hot_encode(values):
    categories = sorted(set(values))
    encoded = []

    for value in values:
        encoded.append([1 if value == c else 0 for c in categories])

    return encoded, categories


# A3 - Dataset Encoding
# GenAI tool used: ChatGPT
def encode_dataset(data):
    new = data.drop(columns=["Dt_Customer"])

    new["Education"], edu_map = label_encode(list(new["Education"]))

    matrix, categories = one_hot_encode(list(new["Marital_Status"]))
    new = new.drop(columns=["Marital_Status"])

    for i, category in enumerate(categories):
        new["Marital_" + category] = [row[i] for row in matrix]

    return new, edu_map, categories


# A4 - Minkowski Distance
# GenAI tool used: ChatGPT
def minkowski_distance(a, b, p):
    return sum(abs(a[i] - b[i]) ** p for i in range(len(a))) ** (1 / p)


# A5 - Distance for p = 1 to 10
# GenAI tool used: ChatGPT
def distance_range(a, b, max_p):
    p_values = list(range(1, max_p + 1))
    distances = [minkowski_distance(a, b, p) for p in p_values]
    return p_values, distances


# A6 - Compare with SciPy
# GenAI tool used: ChatGPT
def compare_scipy(a, b, max_p):
    rows = []

    for p in range(1, max_p + 1):
        mine = minkowski_distance(a, b, p)
        scipy_value = scipy.spatial.distance.minkowski(a, b, p)
        rows.append([p, mine, scipy_value, abs(mine - scipy_value)])

    return rows


# A7 - Dot Product and Norm
# GenAI tool used: ChatGPT
def dot_product(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))


def euclidean_norm(a):
    return dot_product(a, a) ** 0.5


# A8 - Mean, Variance and Standard Deviation
# GenAI tool used: ChatGPT
def mean(data):
    return sum(data) / len(data)


def variance(data):
    m = mean(data)
    return sum((x - m) ** 2 for x in data) / len(data)


def standard_deviation(data):
    return variance(data) ** 0.5


def matrix_statistics(matrix):
    means = []
    variances = []
    stds = []

    for i in range(len(matrix[0])):
        column = [row[i] for row in matrix]
        means.append(mean(column))
        variances.append(variance(column))
        stds.append(standard_deviation(column))

    return means, variances, stds


# A9 - Compare with NumPy
# GenAI tool used: ChatGPT
def compare_statistics(matrix):
    my_means, my_vars, my_stds = matrix_statistics(matrix)

    np_means = np.mean(matrix, axis=0)
    np_stds = np.std(matrix, axis=0)

    rows = []

    for i in range(len(my_means)):
        rows.append([
            my_means[i],
            np_means[i],
            abs(my_means[i] - np_means[i]),
            my_stds[i],
            np_stds[i],
            abs(my_stds[i] - np_stds[i])
        ])

    return rows


# A10 - Histogram
# GenAI tool used: ChatGPT
def histogram_data(feature, buckets):
    counts, edges = np.histogram(feature, bins=buckets)
    return counts, edges, mean(feature), variance(feature)


# A11 - K-Means
# GenAI tool used: ChatGPT
def assign_clusters(data, centroids):
    labels = []

    for point in data:
        distances = [
            minkowski_distance(point, centroid, 2)
            for centroid in centroids
        ]
        labels.append(distances.index(min(distances)))

    return labels


def update_centroids(data, labels, k):
    centroids = []

    for cluster in range(k):
        points = [
            data[i] for i in range(len(data))
            if labels[i] == cluster
        ]

        if points:
            centroid = [
                mean(column) for column in zip(*points)
            ]
            centroids.append(centroid)
        else:
            centroids.append(data[cluster])

    return centroids


def kmeans(data, k, max_iterations=100):
    centroids = [
        list(data[i]) for i in range(k)
    ]

    for _ in range(max_iterations):
        labels = assign_clusters(data, centroids)
        new_centroids = update_centroids(data, labels, k)

        if new_centroids == centroids:
            break

        centroids = new_centroids

    return centroids, labels


if __name__ == "__main__":

    data = pd.read_excel(
        "Lab Session Data (1).xlsx",
        sheet_name="marketing_campaign"
    )

    # A3
    encoded, edu_map, marital_categories = encode_dataset(data)

    print("Original shape:", data.shape)
    print("Encoded shape:", encoded.shape)

    # Remove missing values
    vectors = encoded.fillna(0)
    matrix = vectors.values.tolist()

    # A5
    a = matrix[0]
    b = matrix[1]

    p_values, distances = distance_range(a, b, 10)

    for p, d in zip(p_values, distances):
        print("p =", p, "distance =", d)

    plt.plot(p_values, distances, marker="o")
    plt.xlabel("p")
    plt.ylabel("Minkowski Distance")
    plt.show()

    # A6
    for row in compare_scipy(a, b, 10):
        print(row)

    # A7
    print("Dot product:", dot_product(a, b))
    print("NumPy dot:", np.dot(a, b))

    print("Norm:", euclidean_norm(a))
    print("NumPy norm:", np.linalg.norm(a))

    # A8
    means, variances, stds = matrix_statistics(matrix)

    print("Means:", means)
    print("Variances:", variances)
    print("Standard deviations:", stds)

    # A9
    for row in compare_statistics(matrix):
        print(row)

    # A10
    feature = list(vectors["MntWines"])
    counts, edges, feature_mean, feature_variance = histogram_data(
        feature, 10
    )

    print("Mean:", feature_mean)
    print("Variance:", feature_variance)

    plt.hist(feature, bins=10)
    plt.xlabel("MntWines")
    plt.ylabel("Frequency")
    plt.show()

    # A11
    centroids, labels = kmeans(matrix, 3)

    print("K-Means centroids:", centroids)

    for cluster in range(3):
        print(
            "Cluster", cluster,
            "size =", labels.count(cluster)
        )