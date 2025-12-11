import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

class GPDisturbanceEstimator:
    """
    A robust wrapper for Gaussian Process Regression to estimate 
    time-series disturbances.
    
    Attributes:
        length_scale (float): The initial length scale for the RBF kernel.
        noise_level (float): The initial noise level for the White kernel.
    """
    def __init__(self, 
                 length_scale=1.0, 
                 length_scale_bounds=(1e-2, 1e2),
                 noise_level=1.0, 
                 noise_level_bounds=(1e-10, 1e+2),
                 n_restarts=10):
        
        # Define Kernel: Constant * RBF (Signal) + WhiteKernel (Noise)
        # This structure allows the model to separate signal from sensor noise
        self.kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=length_scale, length_scale_bounds=length_scale_bounds) + \
                      WhiteKernel(noise_level=noise_level, noise_level_bounds=noise_level_bounds)
        
        self.model = GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=n_restarts)
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """
        Fits the GP to the noisy observation data.
        
        Args:
            X_train (np.array): Training inputs (Time). Shape (N, 1).
            y_train (np.array): Training targets (Disturbance). Shape (N,).
        """
        self.model.fit(X_train, y_train)
        self.is_fitted = True

    def predict(self, X_query):
        """
        Predicts mean and uncertainty over a query range.
        
        Returns:
            mean (np.array): The estimated signal.
            std (np.array): The uncertainty (sigma).
        """
        if not self.is_fitted:
            raise RuntimeError("Estimator must be fitted before prediction.")
        
        return self.model.predict(X_query, return_std=True)