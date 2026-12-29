import optuna
import numpy as np

from sklearn.model_selection import train_test_split
from rv_forecasting.gbdt_module import RVForecasting_GBDT
from rv_forecasting.data_module import DataModule, DataPreprocessing

import warnings
warnings.filterwarnings("ignore")




# Prepare features X and labels y

HORIZONS = ['24h']

TARGET = 'rv_24'

# Input data path
ROOT_DIR = '/Users/zehoo/Documents/Course/波动率预测/DC_Features_20190401_20221224.parquet'

# Raw features
COL_NAMES = ['open', 'high', 'low', 'close', 'vwap', 'twap', 'awap', 'volume','tradeval', 'ntrade', 'ntrade_up', 'ntrade_down', 'ntrade_flat', 'close_ask', 'close_bid', 'close_asksize', 'close_bidsize', 'close_spread', 'nquote']

# Columns to drop
DROP_COLUMNS = ['open', 'high', 'low', 'close', 'vwap', 'twap', 'awap', 'volume',
    'tradeval', 'ntrade', 'ntrade_up', 'ntrade_down', 'ntrade_flat','close_ask', 'close_bid', 'close_asksize', 'close_bidsize']

TRAINING_DELAY_DAYS = 3

# Split the training and validation sets
freq = '1h'
begin_time, end_time = '20190601', '20220601'
dm = [DataModule(ROOT_DIR, freq, base) for base in ['BTC', 'ETH']]
datasets = dict(zip(['BTC', 'ETH'], [dm_i.get_features(starttime=begin_time, endtime=end_time, columns=COL_NAMES) for dm_i in dm]))
dp = DataPreprocessing(datasets=datasets, freq=freq)
data = dp.data_collation(drop_columns=DROP_COLUMNS)
X, y = data.drop(TARGET, axis=1), data[TARGET].astype('float64')
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the optimization objective
def objective(trial):
    # Define the hyperparameter search space
    params = {
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 1.0),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 1.0),
        'objective': 'rmse',  # Fixed at rmse
        'boosting': 'gbdt',   # Fixed at gbdt
        'verbosity': -1,       # Fixed at -1
        'n_jobs': -1,          # Fixed at -1
        'n_iters': 500         # Fixed at 500
    }

    # Create the LightGBM regressor
    rvf = RVForecasting_GBDT('24h', TRAINING_DELAY_DAYS)
    model = rvf.train(X_train, y_train, params)
    predictions = model.predict(X_valid)
    corr = np.corrcoef(y_valid[np.isfinite(y_valid.values)], predictions[np.isfinite(y_valid.values)])[0][1]
    return 1 - corr

if __name__ == '__main__':
    # Create an Optuna study
    study = optuna.create_study(direction='minimize', study_name='optim_search')

    # Run the hyperparameter search
    study.optimize(objective, n_trials=5)

    # Report the best parameters
    best_params = study.best_params
    best_loss = study.best_value

    print("最佳参数配置：", best_params)
    print("最佳IC：", 1 - best_loss)
