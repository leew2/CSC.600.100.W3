from sklearn.ensemble._gradient_boosting import GradientBoostingClassifier


def ModelHandler(X_train, y_train):
    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)
    return model

def PredictHandler(model, X_test):
    return model.predict(X_test)

def EvaluateHandler(y_test, y_pred):
    accuracy = (y_test == y_pred).mean()
    return accuracy

def GetModelParams(model):
    return model.get_params()

def SetModelParams(model, **params):
    model.set_params(**params)
    return model



