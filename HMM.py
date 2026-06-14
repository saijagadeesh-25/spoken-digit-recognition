import numpy as np

class HMM:
    def __init__(self, n_states=5, n_observations=256, n_iter=100, tol=1e-6):
        self.n_states = n_states
        self.n_observations = n_observations
        self.n_iter = n_iter
        self.tol = tol

        self.pi = None
        self.A = None
        self.B = None
    
    def _initialize(self):
        # Initial state: always start from state 0 (left-to-right HMM)
        self.pi = np.zeros(self.n_states)
        self.pi[0] = 1.0

        # Transition matrix
        self.A = np.zeros((self.n_states, self.n_states))
        for i in range(self.n_states):
            if i < self.n_states - 1:
              self.A[i, i] = 0.5
              self.A[i, i+1] = 0.5
            else:
              self.A[i,i] = 1.0
        
        # Random initialization of emission probabilities (discrete)
        rng = np.random.default_rng(42)
        self.B = rng.random((self.n_states, self.n_observations)) + 1e-3
        self.B /= self.B.sum(axis=1, keepdims=True)
    
    def _forward(self, obs):
        T = len(obs)
        alpha  = np.zeros((T, self.n_states))
        scales = np.zeros(T)

        # Initial step
        alpha[0]  = self.pi * self.B[:, obs[0]]
        scales[0] = max(alpha[0].sum(), 1e-300)
        alpha[0] /= scales[0]

        # Recursion
        for t in range(1, T):
            alpha[t]  = (alpha[t-1] @ self.A) * self.B[:, obs[t]]
            scales[t] = max(alpha[t].sum(), 1e-300)
            alpha[t] /= scales[t]

        return alpha, scales
    
    def _backward(self, obs, scales):
        T    = len(obs)
        beta = np.ones((T, self.n_states))
        beta[T-1] = 1.0

        for t in range(T - 2, -1, -1):
            beta[t]  = self.A @ (self.B[:, obs[t+1]] * beta[t+1])
            scale    = max(scales[t+1], 1e-10)
            beta[t] /= scale
            beta[t]  = np.clip(beta[t], 0, 1e15)

            

        return beta
    
    def fit(self, X):
        self._initialize()
        log_likelihood_old = -np.inf

        for iteration in range(self.n_iter):

            # Accumulators for EM
            pi_num = np.zeros(self.n_states)
            A_num  = np.zeros((self.n_states, self.n_states))
            A_den  = np.zeros(self.n_states)
            B_num  = np.zeros((self.n_states, self.n_observations))
            B_den  = np.zeros(self.n_states)
            total_log_likelihood = 0.0

            for obs in X:
                T      = len(obs)

                # E-step
                alpha, scales = self._forward(obs)
                beta          = self._backward(obs, scales)

                gamma  = alpha * beta
                gamma /= (gamma.sum(axis=1, keepdims=True) + 1e-300)
                gamma  = np.nan_to_num(gamma, nan=0.0)

                pi_num += gamma[0]
            
                if T > 1:
                    B_next = self.B[:, obs[1:]]              # (S, T-1)
                    xi = (alpha[:-1, :, np.newaxis]           # (T-1, S, 1)
                          * self.A[np.newaxis, :, :]          # (1,   S, S)
                          * B_next.T[:, np.newaxis, :]        # (T-1, 1, S)
                          * beta[1:, np.newaxis, :])          # (T-1, 1, S)
                    xi /= np.maximum(
                        xi.sum(axis=(1, 2), keepdims=True), 1e-300)
                    A_num += xi.sum(axis=0)
                    A_den += gamma[:-1].sum(axis=0)
                
                np.add.at(B_num, (slice(None), obs),
                          gamma.T)   # gamma.T is (S, T)
                B_den += gamma.sum(axis=0)
            
                
                total_log_likelihood += np.sum(np.log(scales + 1e-300))

            # M-step
            self.pi = pi_num / (pi_num.sum() + 1e-300)
            for s in range(self.n_states):    
                if A_den[s] > 1e-6:
                    self.A[s]  = A_num[s] / A_den[s]
                    self.A[s] /= self.A[s].sum() + 1e-300
                if B_den[s] > 1e-6:
                    self.B[s]  = B_num[s] / B_den[s]
                    self.B[s] /= self.B[s].sum() + 1e-300
            
            if (iteration + 1) % 10 == 0:
                print(f"[Iter {iteration+1}] Log-Likelihood: {total_log_likelihood:.4f}")
                
            if abs(total_log_likelihood - log_likelihood_old) < self.tol:
                print(f"Converged at iteration {iteration+1}.")
                break

            log_likelihood_old = total_log_likelihood
    
    def log_likelihood(self, obs):
        _, scales = self._forward(obs)
        return np.sum(np.log(scales + 1e-300))
    

        
                




        
            
                    
            

            

                
                

            


    

        
        




    