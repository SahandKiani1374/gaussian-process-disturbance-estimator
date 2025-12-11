import numpy as np

class PVDataGenerator:
    """
    Simulates the 'Plant' dynamics. 
    Generates synthetic PV power curves with realistic, heteroscedastic noise profiles.
    """
    def __init__(self, peak_power=1000, peak_time=12, spread=3.5, base_noise=5, peak_noise=75):
        self.peak_power = peak_power
        self.peak_time = peak_time
        self.spread = spread
        self.base_noise = base_noise
        self.peak_noise = peak_noise

    def _true_dynamics(self, time):
        """The underlying physics (Ground Truth)."""
        return self.peak_power * np.exp(-((time - self.peak_time)**2) / (2 * self.spread**2))

    def get_ground_truth(self, t_array):
        """Returns the clean signal for plotting/validation."""
        return self._true_dynamics(t_array)

    def sample_measurement(self, n_samples, time_range=(0, 23)):
        """
        Simulates gathering data from a noisy sensor.
        
        Args:
            n_samples (int): Number of data points to generate.
            time_range (tuple): Start and end time (hours).
            
        Returns:
            t_samples (np.array): Random sample times.
            y_samples (np.array): Noisy measurements.
        """
        t_samples = np.random.uniform(time_range[0], time_range[1], n_samples).reshape(-1, 1)
        
        # Calculate true power at these points
        true_power = self._true_dynamics(t_samples)
        
        # Add heteroscedastic noise (noise is higher when power is higher)
        current_noise_std = self.base_noise + (self.peak_noise - self.base_noise) * (true_power / self.peak_power)
        
        noise = np.random.normal(0, current_noise_std)
        y_samples = true_power + noise
        y_samples = np.maximum(0, y_samples) # Physical constraint: Power >= 0
        
        return t_samples, y_samples