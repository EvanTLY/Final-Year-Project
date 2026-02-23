from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

# Optimal parameter space
param_dist = {
    'n_estimators': randint(100, 1000),
    'max_depth': randint(3, 10),
    'learning_rate': uniform(0.01, 0.3),
    'subsample': uniform(0.6, 0.4),
    'colsample_bytree': uniform(0.6, 0.4),
    'gamma': uniform(0, 5),
    'reg_alpha': uniform(0, 10),
    'reg_lambda': uniform(0, 10),
    'scale_pos_weight': [len(y_train[y_train==0])/len(y_train[y_train==1])]  # From previous imbalance handling
}

# Custom early stopping callback
early_stop = xgb.callback.EarlyStopping(
    rounds=50,
    metric_name='aucpr',
    data_name='validation_0'
)

model = XGBClassifier(
    eval_metric='aucpr', 
    n_jobs=-1,
    callbacks=[early_stop]
)

# Randomized search with cross-validation
search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=100,
    scoring='accuracy',
    cv=5,
    verbose=3,
    random_state=42
)

# Run tuning on engineered features
search.fit(
    X_train_engineered, 
    y_train,
    eval_set=[(X_train_engineered, y_train)],
    verbose=False
)

# Best model
best_xgb = search.best_estimator_