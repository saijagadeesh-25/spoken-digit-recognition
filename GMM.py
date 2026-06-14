import numpy as np

class GMM:
    def __init__(self, n_components=5, max_iter=50, tol=1e-4):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None

    def multivariate_gaussian(self, X, mean, cov):
        D = X.shape[1]
        cov_stable = cov + 1e-2 * np.eye(D)

        det = max(np.linalg.det(cov_stable), 1e-300)
        inv = np.linalg.inv(cov_stable)

        diff = X - mean
        exponent = -0.5 * np.sum(diff @ inv * diff, axis=1)
        norm_const = 1.0 / (np.power(2 * np.pi, D / 2) * np.sqrt(det))

        return norm_const * np.exp(exponent)
    
    def fit(self, X):
        n_samples, n_features = X.shape

        indices = np.random.choice(n_samples, self.n_components, replace=False)
        self.means_ = X[indices].copy()
        self.covariances_ = np.array([np.cov(X, rowvar=False) for _ in range(self.n_components)])
        self.weights_ = np.ones(self.n_components) / self.n_components

        log_likelihood_old = -np.inf

        for i in range(self.max_iter):
            # E-step
            responsibilities = np.zeros((n_samples, self.n_components))

            for k in range(self.n_components):
                responsibilities[:, k] = self.weights_[k] * self.multivariate_gaussian(X, self.means_[k], self.covariances_[k])

            total_resp = np.sum(responsibilities, axis=1, keepdims=True)
            total_resp = np.maximum(total_resp, 1e-300)

            log_likelihood = float(np.sum(np.log(total_resp)))
            responsibilities /= total_resp

            # M-step
            N_k = np.sum(responsibilities, axis=0)

            for k in range(self.n_components):
                if N_k[k] < 1e-6:
                    idx = np.random.choice(n_samples)
                    self.means_[k] = X[idx].copy()
                    continue

                self.means_[k] = np.sum(responsibilities[:, k][:, np.newaxis] * X, axis=0) / N_k[k]
                diff = X - self.means_[k]
                self.covariances_[k] = (
                    (responsibilities[:, k][:, np.newaxis] * diff).T @ diff
                    / N_k[k] + 1e-2 * np.eye(n_features))
                self.weights_[k] = N_k[k] / n_samples
            self.weights_ /= np.sum(self.weights_)    
            
            if np.abs(log_likelihood - log_likelihood_old) < self.tol:
                break
            log_likelihood_old = log_likelihood

    def get_log_likelihood(self, X):
        probs = np.zeros((X.shape[0], self.n_components))

        for k in range(self.n_components):
            probs[:, k] = self.weights_[k] * self.multivariate_gaussian(X, self.means_[k], self.covariances_[k])

        return np.sum(np.log(np.sum(probs, axis=1) + 1e-300))

