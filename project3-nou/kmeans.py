import numpy as np
from sklearn.cluster import KMeans

class KMeansEnv:
    def __init__(self, image):
        self.image = image
        self.pixels = image.reshape(-1, 3) / 255.0
        self.prev_inertia = None

    def step(self, k):
        model = KMeans(n_clusters=k, random_state=42)
        model.fit(self.pixels)

        inertia = model.inertia_ #scor calitate clustering

        if self.prev_inertia is None:
            reward = 0
        else:
            reward = self.prev_inertia - inertia #diferenta dintre invertia anterioara si cea curenta

        self.prev_inertia = inertia

        return reward