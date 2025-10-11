import argparse
import logging
import joblib
from .data_preprocessing import load_data, handle_imbalance, split_data
from .feature_engineering import scale_features, apply_pca
from .models import train_logistic_regression, train_decision_tree, train_random_forest, train_xgboost
from .evaluation import evaluate_model
from .utils import setup_logging, get_spark_session, load_from_hdfs

def main():
    setup_logging()
    parser = argparse.ArgumentParser(description='Credit Card Fraud Detection Pipeline')
    parser.add_argument('--data', type=str, help='Path to CSV or HDFS')
    parser.add_argument('--model', type=str, choices=['logreg', 'dtree', 'rf', 'xgb', 'spark'], default='logreg')
    parser.add_argument('--imbalance', type=str, choices=['smote', 'undersample', 'none'], default='smote')
    parser.add_argument('--pca', type=int, default=None)
    parser.add_argument('--save_model', type=str, default='model.pkl')
    parser.add_argument('--save_pred', type=str, default='predictions.csv')
    parser.add_argument('--tune', action='store_true', help='Enable hyperparameter tuning')
    parser.add_argument('--cv-folds', type=int, default=5, help='Cross-validation folds')
    args = parser.parse_args()

    if args.data.startswith('hdfs://'):
        spark = get_spark_session()
        df = load_from_hdfs(spark, args.data)
        
        # Implement Spark MLlib pipeline
        logging.info('Starting Spark MLlib pipeline')
        from pyspark.ml.feature import VectorAssembler, StandardScaler
        from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
        from pyspark.ml.evaluation import BinaryClassificationEvaluator
        from pyspark.ml import Pipeline
        
        # Prepare features
        feature_cols = [c for c in df.columns if c != "Class"]
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
        
        # Split data
        train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
        
        if args.model == 'spark' or args.model == 'rf':
            classifier = RandomForestClassifier(
                featuresCol="scaledFeatures", 
                labelCol="Class", 
                numTrees=100,
                maxDepth=10,
                seed=42
            )
        else:  # Default to logistic regression for Spark
            classifier = LogisticRegression(
                featuresCol="scaledFeatures", 
                labelCol="Class",
                maxIter=100
            )
        
        # Create pipeline
        pipeline = Pipeline(stages=[assembler, scaler, classifier])
        
        # Train model
        logging.info('Training Spark MLlib model')
        model = pipeline.fit(train_df)
        
        # Make predictions
        predictions = model.transform(test_df)
        
        # Evaluate
        evaluator = BinaryClassificationEvaluator(labelCol="Class", metricName="areaUnderROC")
        auc = evaluator.evaluate(predictions)
        
        evaluator_pr = BinaryClassificationEvaluator(labelCol="Class", metricName="areaUnderPR")
        pr_auc = evaluator_pr.evaluate(predictions)
        
        logging.info(f"Spark MLlib Model Performance:")
        logging.info(f"ROC-AUC: {auc:.4f}")
        logging.info(f"PR-AUC: {pr_auc:.4f}")
        
        # Save model to HDFS
        model_path = args.save_model.replace('.pkl', '_spark_model')
        model.write().overwrite().save(f"hdfs:///user/krisharish/models/{model_path}")
        logging.info(f"Spark model saved to HDFS: {model_path}")
        
        spark.stop()
        return
    else:
        df = load_data(args.data)

    X = df.drop('Class', axis=1)
    y = df['Class']
    X, y = handle_imbalance(X, y, method=args.imbalance)
    X = scale_features(X)
    if args.pca:
        X = apply_pca(X, n_components=args.pca)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Hyperparameter tuning if requested
    if args.tune:
        from sklearn.model_selection import GridSearchCV
        logging.info("Starting hyperparameter tuning")
        
        if args.model == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            base_model = RandomForestClassifier(random_state=42)
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'class_weight': ['balanced', None]
            }
        elif args.model == 'logreg':
            from sklearn.linear_model import LogisticRegression
            base_model = LogisticRegression(max_iter=1000, random_state=42)
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'class_weight': ['balanced', None],
                'solver': ['liblinear', 'saga']
            }
        elif args.model == 'xgb':
            from xgboost import XGBClassifier
            base_model = XGBClassifier(random_state=42, eval_metric='logloss')
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0]
            }
        else:
            logging.info("Hyperparameter tuning not implemented for this model")
            args.tune = False
        
        if args.tune:
            grid_search = GridSearchCV(
                base_model, 
                param_grid, 
                cv=args.cv_folds, 
                scoring='f1',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            logging.info(f"Best parameters: {grid_search.best_params_}")
            logging.info(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            # Train without tuning
            if args.model == 'logreg':
                model = train_logistic_regression(X_train, y_train)
            elif args.model == 'dtree':
                model = train_decision_tree(X_train, y_train)
            elif args.model == 'rf':
                model = train_random_forest(X_train, y_train)
            elif args.model == 'xgb':
                model = train_xgboost(X_train, y_train)
    else:
        # Train without tuning
        if args.model == 'logreg':
            model = train_logistic_regression(X_train, y_train)
        elif args.model == 'dtree':
            model = train_decision_tree(X_train, y_train)
        elif args.model == 'rf':
            model = train_random_forest(X_train, y_train)
        elif args.model == 'xgb':
            model = train_xgboost(X_train, y_train)

    # Cross-validation evaluation
    if args.cv_folds > 1:
        from sklearn.model_selection import cross_val_score
        cv_scores = cross_val_score(model, X_train, y_train, cv=args.cv_folds, scoring='f1')
        logging.info(f"Cross-validation F1 scores: {cv_scores}")
        logging.info(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    metrics = evaluate_model(model, X_test, y_test)
    logging.info(f"Evaluation metrics: {metrics}")
    joblib.dump(model, args.save_model)
    logging.info(f"Model saved to {args.save_model}")
    import pandas as pd
    pd.DataFrame({'y_true': y_test, 'y_pred': model.predict(X_test)}).to_csv(args.save_pred, index=False)
    logging.info(f"Predictions saved to {args.save_pred}")

if __name__ == '__main__':
    main()
