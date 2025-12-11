import numpy as np
import matplotlib.pyplot as plt
from gp_estimator import GPDisturbanceEstimator
from pv_generator import PVDataGenerator

# --- CONFIGURATION ---
N_SAMPLES = 300
TIME_RANGE = (0, 24)

def main():
    # 1. Instantiate the Plant (The Environment)
    plant = PVDataGenerator(peak_power=1000, peak_time=12, spread=3.5)
    
    # 2. Instantiate the Estimator (The Control Tool)
    # We pass explicit hyperparameters here based on our knowledge of the system
    gp_estimator = GPDisturbanceEstimator(
        length_scale=2.0,       # Guess: variations happen over ~2 hour windows
        noise_level=5.0,        # Guess: sensor has some baseline noise
        n_restarts=5
    )

    # 3. Data Collection Phase
    print("Collecting sensor data...")
    t_train, y_train = plant.sample_measurement(N_SAMPLES, TIME_RANGE)
    
    # Create continuous time array for validation
    t_continuous = np.linspace(TIME_RANGE[0], 23, 200).reshape(-1, 1)
    y_true_plot = plant.get_ground_truth(t_continuous)

    # 4. Training Phase
    print("Training GP Estimator...")
    gp_estimator.fit(t_train, y_train)

    # 5. Prediction Phase
    print("Predicting disturbance profile...")
    y_mean, y_std = gp_estimator.predict(t_continuous)

    # 6. Visualization
    plot_results(t_train, y_train, t_continuous, y_true_plot, y_mean, y_std)

def plot_results(t_train, y_train, t_continuous, y_true, y_mean, y_std):
    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    # Plot Raw Data
    plt.scatter(t_train, y_train, color='blue', alpha=0.3, label='Noisy Sensor Data')
    
    # Plot Ground Truth
    plt.plot(t_continuous, y_true, color='green', linestyle='--', linewidth=2.5, label='True PV Curve (Hidden)')

    # Plot GP Estimate
    plt.plot(t_continuous, y_mean, color='red', linewidth=2.5, label='GP Estimate')
    plt.fill_between(
        t_continuous.ravel(), 
        y_mean.ravel() - 1.96 * y_std, # 95% Confidence (2 Sigma)
        y_mean.ravel() + 1.96 * y_std, 
        color='red', alpha=0.2, label="95% Confidence Interval"
    )

    # Style Formatting
    plt.xlabel('Hours of the Day', fontweight='bold', fontstyle='italic', fontsize=15)
    plt.ylabel('PV Power (kW)', fontweight='bold', fontstyle='italic', fontsize=15)
    plt.title('Disturbance Estimation using Gaussian Processes', fontweight='bold', fontstyle='italic', fontsize=16)

    plt.xticks(np.arange(0, 25, 2), fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim([0, 23])
    plt.ylim([0, 1200])

    ax.grid(which='major', linestyle='-', linewidth='0.5', color='gray')
    ax.minorticks_on()
    ax.grid(which='minor', linestyle=':', linewidth='0.5', color='lightgray')
    
    legend = plt.legend(loc='upper left', fontsize=14)
    plt.setp(legend.get_texts(), fontweight='bold')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()