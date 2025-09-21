from MetricHandler import MetricHandler as MetricH
from Modelhandler import ModelHandler as Modelh
from PreProcess import PreprocessHandler as ProcessH



def main():
    X_train, X_test, y_train, y_test = ProcessH()
    model = Modelh(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = MetricH(y_test, y_pred)
    print("Hello, World!")
    print("Metrics: ", metrics)
    

if __name__ == "__main__":
    main()

