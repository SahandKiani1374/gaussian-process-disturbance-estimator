\*\*Gaussian Process Disturbance Estimator\*\*\
\
\_(Note: Save the plot you generated as result\_plot.png inside an images folder to make this appear!)\_\
\
\*\*1\. Project Overview\*\*\
\
This repository implements a \*\*non-parametric disturbance estimator\*\* using Gaussian Processes (GPs). In control engineering, unmeasured disturbances (such as cloud cover in PV systems or wind gusts in robotics) often degrade system performance.\
\
This tool approximates the underlying function of a disturbance from noisy, sparse sensor data. Crucially, it provides \*\*Uncertainty Quantification\*\* (2σ confidence intervals), allowing for the implementation of Robust Control or Chance-Constrained MPC strategies.\
\
\*\*2\. Code Structure\*\*\
\
The project is modularized to separate the \_estimation logic\_ from the \_physical plant simulation\_.\
\
• gp\_estimator.py: The core class wrapping sklearn.gaussian\_process. It handles kernel definitions, hyperparameter constraints, and fitting/prediction.\
\
• pv\_generator.py: A simulation of a "Plant" (Environment). It generates ground-truth data mixed with heteroscedastic noise (noise varying with signal magnitude) to stress-test the estimator.\
\
• main\_example.py: The execution script that integrates the plant and estimator, performs the training, and visualizes the results.\
\
\*\*3\. How It Works\*\*\
\
The estimator uses a composite Kernel function (k) to model the physical system:\
\
\*\*1 Signal Component (RBF):\*\* The Radial Basis Function captures the smooth, continuous dynamics of the physical disturbance (e.g., the rise and fall of solar power).\
\
\*\*2 Noise Component (White Kernel):\*\* Explicitly models sensor noise (σn2 ). This prevents the estimator from "overfitting" to measurement noise, ensuring the control signal remains smooth.\
\
\*\*4\. How to Extend to Any Dataset\*\*\
\
This code is designed to be "model-agnostic." You can replace the synthetic pv\_generator with any real-world time-series dataset (CSV, SQL, or live sensor stream).

