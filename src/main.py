from MetricHandler import MetricHandler as MetricH, PrintMetrics
from Modelhandler import ModelHandler as Modelh
from PreProcess import PreprocessHandler as ProcessH, EDA



def main():
    EDA()
    X_train, X_test, y_train, y_test = ProcessH()
    model = Modelh(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = MetricH(y_test, y_pred)
    feature_importances = model.feature_importances_
    print("Feature Importances:")
    for i, v in enumerate(feature_importances):
        print(f"Feature {i}: {v}")
    print("Evaluation Metrics:")
    PrintMetrics(metrics)

if __name__ == "__main__":
    main()

