simulated_data.py creates simulated test and train data for parameters alpha in [-0.4, -0.3, -0.2, -0.1] and N in [15, 30, 60, 120].

Inside the file the functions fractional_BM_paths, rough_vol_process,stock_price_process and forward_variance_paths are defined and can be used to create training and testing data.

On execution of simulated_data.py the test and training data is stored in npy files in the structure `./alpha_{alpha}/N_{N}`.