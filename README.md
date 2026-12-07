# IMU-Motion-Sensor-Filter-Simulation

A simulated environment where fake IMU data is denoised and filtered, before being decoded into orientation data. This
project is supposed to serve as a broad template before the actual C implementation on the Raspberry Pico 2.

**What's in Here**  
*imu_sim.py* - Builds the true angle and models the two sensors, will save the data to CSV. Config is store in one SimConfig file with a fixed seed, which means the data is perfectly deterministic.  
*plot_sim.py* - Runs the simulation, prints any errors and plots the result.  
*requirements.txt* - Contains the dependencies for the project.

**To Run It**  
.venv\Scripts\python plot_sim.py                    # tilts profile  
.venv\Scripts\python plot_sim.py --profile sine       
.venv\Scripts\python plot_sim.py --csv data.csv     # dump the raw samples into a CSV
