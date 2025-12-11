# Gaussian Process Disturbance Estimator

![Result Plot](images/result_plot.png)
*(Note: Ensure you have an 'images' folder with your plot named 'result_plot.png')*

## 1. Project Overview
This repository implements a **non-parametric disturbance estimator** using Gaussian Processes (GPs). In control engineering, unmeasured disturbances (such as cloud cover in PV systems or wind gusts in robotics) often degrade system performance.

This tool approximates the underlying function of a disturbance from noisy, sparse sensor data. Crucially, it provides **Uncertainty Quantification** ($2\sigma$ confidence intervals), allowing for the implementation of Robust Control or Chance-Constrained MPC strategies.

## 2. Code Structure
The project is modularized to separate the *estimation logic* from the *physical plant simulation*.

* `gp_estimator.py`: The core class wrapping `sklearn.gaussian_process`. It handles kernel definitions, hyperparameter constraints, and fitting/prediction.
* `pv_generator.py`: A simulation of a "Plant" (Environment). It generates ground-truth data mixed with heteroscedastic noise (noise varying with signal magnitude) to stress-test the estimator.
* `main_example.py`: The execution script that integrates the plant and estimator, performs the training, and visualizes the results.

## 3. How It Works
The estimator uses a composite Kernel function ($k$) to model the physical system:

1. **Signal Component (RBF):** The Radial Basis Function captures the smooth, continuous dynamics of the physical disturbance (e.g., the rise and fall of solar power).
2. **Noise Component (White Kernel):** Explicitly models sensor noise ($\sigma_n^2$). This prevents the estimator from "overfitting" to measurement noise, ensuring the control signal remains smooth.

## 4. Mathematical Formulation
This project uses a Gaussian Process (GP) to approximate the disturbance function $f(x)$ assuming:

$$y = f(x) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma_n^2)$$

Where:
* $y$ is the noisy sensor measurement.
* $x$ is the input vector (time).
* $\sigma_n^2$ is the variance of the white noise (sensor noise).

The GP is defined by a mean function $m(x)$ (assumed 0 prior to training) and a covariance kernel $k(x, x')$:

$$f(x) \sim \mathcal{GP}(0, k(x, x'))$$

The posterior distribution at a new query point $x_*$ is given by:

$$\bar{f}_* = K_*^T (K + \sigma_n^2 I)^{-1} y$$
$$\mathbb{V}[f_*] = k(x_*, x_*) - K_*^T (K + \sigma_n^2 I)^{-1} K_*$$

The variance $\mathbb{V}[f_*]$ provides the confidence interval used for robust control.

## 5. How to Extend to Any Dataset
This code is designed to be "model-agnostic." You can replace the synthetic `pv_generator` with any real-world time-series dataset (CSV, SQL, or live sensor stream).

To use your own data:
1. Load your data into numpy arrays `X_train` (inputs) and `y_train` (targets).
2. Instantiate `GPDisturbanceEstimator` with appropriate length-scale guesses.
3. Call `.fit(X_train, y_train)`.
